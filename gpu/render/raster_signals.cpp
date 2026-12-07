// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, fences, labels, timestamps and occlusion results the guest observes, written
// when the GPU has done the work before them, and the GPU watchdog.

#include "memory/chunk_epoch.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include <algorithm>
#include <fmt/format.h>
#include "shim/bb_env.h"

#include "bbport_free_check.h"
#include "render/game_vk_idle_flush.h"
#include "render/game_vk_recorder.h"
#include "render/raster_internal.h"
#include "render/submit_mutex.h"
#include "render/thread_stacks.h"
#include "bbport_copy.h"
#include "bbport_threads.h"
#include "bbport_toggles.h"
#include <pthread.h>

namespace BbCp {
std::uint32_t MoreQueuedSubmitsHint() noexcept;
std::uint32_t PeekCpuObservedBoundary() noexcept;
std::uint32_t ConsumeCpuObservedBoundary() noexcept;
} // namespace BbCp

namespace Vulkan {

void Rasterizer::PublishSignals() {
    // Only the recording thread, or the GPU command thread while it is idle (drained), touches
    // them; other threads (a guest thread reading back) leave them to those.
    const bool on_b = DrawPipe::OnStageB();
    if (!(on_b || (OnStageA() && DrawPipeIdle()))) {
        return;
    }
    // Fences of the packets before this one (stage B), or of all (stage A, drained).
    const u64 upto = draw_pipe ? (on_b ? draw_pipe->Consumed() : draw_pipe->Head()) : 0;
    static const bool labels_lockfree_pub = !bb_env_off("BB_SUBMIT_LABELS_LOCKFREE");
    if ((submit_coalescer.Enabled() || labels_lockfree_pub) &&
        local_signal_count.load(std::memory_order_acquire) == 0) {
        if (signals_published_upto.load(std::memory_order_relaxed) != upto) {
            signals_published_upto.store(upto, std::memory_order_release);
        }
        return;
    }
    // Pass workers may push signals too (BB_PASS_POOL_LOCK=0).
    std::unique_lock local_lk{local_signals_mutex};
    if (local_signals.empty()) {
        signals_published_upto.store(upto, std::memory_order_release);
        return;
    }
    bool was_empty;
    {
        std::scoped_lock lk{gpu_signals_mutex};
        if (!gpu_signal_started) {
            gpu_signal_thread =
                std::jthread([this](std::stop_token token) { GpuSignalLoop(token); });
            gpu_signal_started = true;
        }
        was_empty = gpu_signals.empty();
        for (auto& pending : local_signals) {
            gpu_signals.push_back(std::move(pending));
        }
        submit_coalescer.SetPendingCpuSignals(static_cast<u32>(gpu_signals.size()));
    }
    local_signals.clear();
    local_signal_count.store(0, std::memory_order_release);
    signals_published_upto.store(upto, std::memory_order_release);
    if (was_empty) {
        gpu_signals_cv.notify_one();
    }
}

void Rasterizer::SignalAfterGpu(std::function<void()> signal, VAddr label, u64 value) {
    if (PassTasks::tls_signals != nullptr) {
        // A pass worker: kept with the pass and queued at its stitch, in pass order (workers
        // record passes out of order; a later pass's label must not go before an earlier one's).
        PassTasks::tls_signals->push_back({std::move(signal), label, value});
        return;
    }
    FlushPost(); // BB_POST_THREAD: after the draws queued for packing
    if (DrawPipe::OnStageB()) {
        // Kept here until the end of the guest submission or the next flush (in tick order).
        std::scoped_lock local_lk{local_signals_mutex};
        local_signals.push_back({scheduler.CurrentTick(), std::move(signal), label, value});
        local_signal_count.store(u32(local_signals.size()), std::memory_order_release);
        return;
    }
    if (OnStageA() && DrawPipeIdle()) {
        PublishSignals(); // the recording thread's come first (it is idle)
    }
    bool was_empty;
    {
        std::scoped_lock lk{gpu_signals_mutex};
        if (!gpu_signal_started) {
            gpu_signal_thread =
                std::jthread([this](std::stop_token token) { GpuSignalLoop(token); });
            gpu_signal_started = true;
        }
        was_empty = gpu_signals.empty();
        gpu_signals.push_back({scheduler.CurrentTick(), std::move(signal), label, value});
        submit_coalescer.SetPendingCpuSignals(static_cast<u32>(gpu_signals.size()));
    }
    // The signal thread waits on the condition only with nothing queued (else it waits for the
    // GPU and takes the rest when it gets back): no notify per fence (~60 a frame).
    if (was_empty) {
        gpu_signals_cv.notify_one();
    }
}

void Rasterizer::QueuePassSignals(u64 tick, std::vector<PassTasks::Signal>& signals) {
    if (signals.empty()) {
        return;
    }
    // Straight into the queue the signal thread waits on (PendingSignalValue sees them): the end of
    // its guest submission may have run on the sequencer already. The recording thread's held
    // signals go first: they are older than any open pass (the sequencer queues signals only
    // after waiting for the workers). No request to the GPU command thread: one drained the draw
    // pipe each time (stage A waited 44 %). The next end of a guest submission submits the work
    // they wait for (HasUnsubmittedSignals); GpuSignalLoop asks after 50 ms otherwise.
    bool was_empty;
    {
        std::scoped_lock local_lk{local_signals_mutex};
        std::scoped_lock lk{gpu_signals_mutex};
        if (!gpu_signal_started) {
            gpu_signal_thread =
                std::jthread([this](std::stop_token token) { GpuSignalLoop(token); });
            gpu_signal_started = true;
        }
        was_empty = gpu_signals.empty();
        for (auto& pending : local_signals) {
            gpu_signals.push_back(std::move(pending));
        }
        local_signals.clear();
        local_signal_count.store(0, std::memory_order_release);
        for (auto& pending : signals) {
            gpu_signals.push_back({tick, std::move(pending.signal), pending.label, pending.value});
        }
        submit_coalescer.SetPendingCpuSignals(static_cast<u32>(gpu_signals.size()));
    }
    signals.clear();
    if (was_empty) {
        gpu_signals_cv.notify_one();
    }
}

bool Rasterizer::LabelsMayRunInPass() {
    if (BbFreeCheck::Enabled() || texture_cache.DownloadsQueued() ||
        (occlusion && occlusion->HasPendingResults())) {
        return false;
    }
    if (!timestamps) {
        timestamps = std::make_unique<GpuTimestamps>(instance, scheduler, buffer_cache);
    }
    return true;
}

namespace {
bool CommandWritesOnGpu() {
    static const bool enabled = [] {
        const char* env = bb_env("BB_GPU_COMMAND_WRITES");
        return !env || env[0] != '0';
    }();
    return enabled;
}
} // namespace

bool Rasterizer::WriteDataGoesOnGpu(VAddr address, u32 size) {
    // In place in the game's memory (the layer's memory module): CommandWriteTarget finds it
    // there (a mirror over it is demoted or written too, on the worker).
    return CommandWritesOnGpu() && size != 0 && (address | size) % 4 == 0 &&
           VideoCore::BufferCache::LayerActive() && buffer_cache.LayerInPlace(address, size).has_value();
}

void Rasterizer::RequestSignalFlush() {
    if (signal_flush_requested.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    static constexpr u8 none = 0;
    RunInOrder(
        [](Rasterizer& self, const u8*) {
            self.signal_flush_requested.store(false, std::memory_order_release);
            self.PublishSignals();
            if (self.HasUnsubmittedSignals()) {
                self.Flush();
            }
        },
        &none, 0, BbToggle::PipelinedTasks, false);
}

bool Rasterizer::SignalsPublished(u64 position) const {
    return !draw_pipe || signals_published_upto.load(std::memory_order_acquire) >= position;
}

namespace {
[[nodiscard]] inline bool SubmitLabelsLockfreeWanted() noexcept {
    static const bool enabled = !bb_env_off("BB_SUBMIT_LABELS_LOCKFREE");
    return enabled;
}

[[nodiscard]] inline bool DgpuDrainCoalesceWanted(bool is_integrated) noexcept {
    if (const char* v = bb_env("BB_DGPU_DRAIN_COALESCE"); v != nullptr && v[0] != '\0') {
        return !bb_env_off("BB_DGPU_DRAIN_COALESCE");
    }
    return !is_integrated;
}
} // namespace

bool Rasterizer::HasUnsubmittedSignals() {
    FlushPost(); // BB_POST_THREAD: after the draws queued for packing
    if (local_signal_count.load(std::memory_order_acquire) != 0) {
        return true; // for the current tick, held by the recording thread
    }
    const u64 cur_tick = scheduler.CurrentTick();
    const bool coalesce_on = submit_coalescer.Enabled();
    if (coalesce_on || SubmitLabelsLockfreeWanted()) {
        if (submit_coalescer.HasUnsubmitted(cur_tick)) {
            return true;
        }
        if (coalesce_on) {
            if (game_vk_idle_units_tick == cur_tick && game_vk_idle_units > 0) {
                return true;
            }
            if (HasPendingGameVkSpans()) {
                return true;
            }
        }
        if (submit_coalescer.PendingCpuSignals() == 0) {
            return false;
        }
    }
    std::scoped_lock lk{gpu_signals_mutex};
    return !gpu_signals.empty() && gpu_signals.back().tick >= cur_tick;
}

std::string Rasterizer::DescribeSignals() {
    auto* semaphore = scheduler.GetWorkSemaphore();
    semaphore->Refresh();
    std::string out = fmt::format(
        "  GPU finished tick {}, recording {}, handed to the queue {}; draw pipe {} (backlog {} "
        "bytes); {} signals held by the recording thread\n",
        semaphore->KnownGpuTick(), scheduler.CurrentTick(), scheduler.SubmittedTick(),
        DrawPipeIdle() ? "idle" : "busy", draw_pipe ? draw_pipe->Backlog() : 0,
        local_signal_count.load(std::memory_order_acquire));
    std::scoped_lock lk{gpu_signals_mutex};
    out += fmt::format("  {} signals wait for the GPU", gpu_signals.size());
    if (!gpu_signals.empty()) {
        const auto& front = gpu_signals.front();
        const auto& back = gpu_signals.back();
        out += fmt::format(": first tick {} (label {:#x} = {:#x}), last tick {} (label {:#x} = "
                           "{:#x})",
                           front.tick, front.label, front.value, back.tick, back.label, back.value);
    }
    out += '\n';
    return out;
}


bool Rasterizer::WriteDataOnGpu(VAddr address, const void* data, u32 size) {
    FlushPendingGameVkSpans();
    BbGnmAdmitContracts::NoteGpuCommandWrite(address, size);
    if (!CommandWritesOnGpu() || size == 0 || (address | size) % 4 != 0) {
        return false;
    }
    // bbport BB_LAYER_MEMORY: a range whole in a mirror is written there too (asked first: the
    // target demotes it otherwise).
    const auto mirror = buffer_cache.CommandWriteMirror(address, size);
    const auto target = buffer_cache.CommandWriteTarget(address, size);
    if (!target) {
        return false;
    }
    if (mirror) {
        runtime.UpdateBuffer(mirror->first, mirror->second, {static_cast<const u8*>(data), size});
    }
    runtime.UpdateBuffer(target->first, target->second, {static_cast<const u8*>(data), size});
    BbMem::ChunkEpoch::Bump(address, size); // the game's memory in place changed
    // Bulk WRITE_DATA can initialize texture memory (including the private FX-history
    // clears). A cached Vulkan image at this address must be reuploaded from the new
    // buffer contents if fully overwritten. Otherwise a reload can keep the previous owner's image despite
    // the clear. Scalar fence/label writes retain their fast path.
    if (size > sizeof(u64)) {
        texture_cache.InvalidateMemoryFromGPU(address, size);
    }
    if (size <= sizeof(u64)) {
        u64 value = 0;
        std::memcpy(&value, data, size);
        if ((submit_coalescer.Enabled() || SubmitLabelsLockfreeWanted()) &&
            PassTasks::tls_signals == nullptr) {
            const u64 now_ns =
                submit_coalescer.Enabled()
                    ? static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count())
                    : 0u;
            submit_coalescer.RecordGpuLabel(address, value, scheduler.CurrentTick(), now_ns);
        } else {
            SignalAfterGpu([] {}, address, value);
        }
    }
    return true;
}

bool Rasterizer::OcclusionTranslated() {
    // Vulkan occlusion queries (BB_OCCLUSION_QUERIES=0: the fixed sequence written when decoded,
    // everything visible, as in the 0.3 model). A pass drawn at another size than the game's target
    // (the reduced scene with an upscaler, the output-size UI) has its samples scaled to the game's
    // resolution (OcclusionQueries::SetPassScale): the game read 1/4 or 1/9 of the PS4's counts
    // before (a lamp in Oedon Chapel: 84 286 and 37 455 samples instead of 337 280). With them its
    // glow was once seen to flash grey; not reproduced since (8 directions, the camera still, and
    // turning; 640x360 and 3840x2160 output).
    static const bool enabled = !bb_env_off("BB_OCCLUSION_QUERIES");
    // Experiment bit 4 of BB_TOGGLE_FILE: the fixed sequence while the game runs (A/B).
    return enabled && !BbToggle::Experiment(4);
}

bool Rasterizer::OcclusionEvent(VAddr address, u32 pairs) {
    FlushPendingGameVkSpans();
    if (!OcclusionTranslated() || pairs == 0) {
        return false;
    }
    if (!occlusion) {
        occlusion = std::make_unique<OcclusionQueries>(instance, scheduler, buffer_cache);
    }
    occlusion->Event(address, pairs);
    return true;
}

bool Rasterizer::IsOcclusionQueryOpen() const noexcept {
    return occlusion != nullptr && occlusion->QueryOpen();
}

u64 Rasterizer::OcclusionEvents() const {
    return occlusion ? occlusion->Events() : 0;
}

bool Rasterizer::OnOcclusionPageAccess(VAddr addr, u64 rip, bool write, bool gpu_thread) {
    return occlusion && occlusion->OnAccess(addr, rip, write, gpu_thread);
}

bool Rasterizer::OnVramDataAccess(VAddr addr, bool gpu_thread) {
    using Caller = VideoCore::BufferCache::TrapCaller;
    // Who reads GPU data there (the first few, by thread name).
    static std::atomic<u32> told{0};
    if (told.fetch_add(1, std::memory_order_relaxed) < 16) {
        char name[32] = "?";
        pthread_getname_np(pthread_self(), name, sizeof(name));
        std::printf("Layer read trap: %#llx read by thread %s (%s)\n", (unsigned long long)addr,
                    name,
                    gpu_thread ? (OnStageA() ? "GPU command thread" : "recording thread")
                    : BineHost::GetFaultRecover() ? "speculative reader"
                    : BbCopy::OnCopyThread() || BbThreads::gpu_side_helper ? "GPU-side helper"
                                             : "guest or other");
    }
    if (!gpu_thread) {
        if (BineHost::GetFaultRecover()) {
            // A speculative reader (draw preparation) gives up at its recovery point; the draw
            // is prepared by the GPU command thread. It must not wait for that thread.
            return false;
        }
        if (BbCopy::OnCopyThread() || BbThreads::gpu_side_helper) {
            // The submissions wait for the copy threads: never wait for the command thread here
            // (as the recording thread: submitted GPU data is waited for, unsubmitted read as is).
            return buffer_cache.LayerReadTrapHit(addr, Caller::RecordingThread);
        }
        return buffer_cache.LayerReadTrapHit(addr, Caller::Guest);
    }
    if (OnStageA()) {
        // The copy back may flush the scheduler and record copies: the recording thread idle.
        DrainDrawPipe();
        return buffer_cache.LayerReadTrapHit(addr, Caller::CommandThread);
    }
    return buffer_cache.LayerReadTrapHit(addr, Caller::RecordingThread);
}

bool Rasterizer::WriteTimestampOnGpu(VAddr address, bool end_of_pipe) {
    FlushPendingGameVkSpans();
    BbGnmAdmitContracts::NoteGpuCommandWrite(address, sizeof(u64));
    // BB_GPU_TIMESTAMPS=0: written by the CPU (EOP: once the GPU is done; COPY_DATA: when decoded).
    static const bool enabled = !bb_env_off("BB_GPU_TIMESTAMPS");
    if (!enabled || address % 8 != 0) {
        return false;
    }
    if (!timestamps) {
        timestamps = std::make_unique<GpuTimestamps>(instance, scheduler, buffer_cache);
    }
    return timestamps->Write(address, end_of_pipe);
}

bool Rasterizer::WriteLabelOnGpu(VAddr address, u64 value, u32 num_bytes) {
    FlushPendingGameVkSpans();
    BbGnmAdmitContracts::NoteGpuCommandWrite(address, num_bytes);
    // Off by default on GFX8 (Polaris, RX 4xx/5xx): the guest stalls there with labels written by
    // the GPU (#203, RX 580: nothing submitted for 5 s after the first cutscene; BB_FREE_CHECK=1,
    // which also turns them off, fixes it). BB_GPU_LABELS=1 forces them on.
    static const bool enabled = [this] {
        const char* env = bb_env("BB_GPU_LABELS");
        if (!env && instance.IsAmdGfx8()) {
            std::printf("GPU: end-of-pipe labels are written by a CPU thread after the GPU "
                        "(GFX8; BB_GPU_LABELS=1: by the GPU)\n");
            return false;
        }
        return !env || env[0] != '0';
    }();
    if (!enabled || BbFreeCheck::Enabled() || (num_bytes != 4 && num_bytes != 8) ||
        address % num_bytes != 0) {
        return false;
    }
    const auto target = buffer_cache.GuestChunkSource(address, num_bytes);
    if (!target) {
        return false;
    }
    static const bool force_portable = [] {
        const char* env = bb_env("BB_GPU_LABELS_PORTABLE");
        return env && env[0] != '0';
    }();
    const bool marker = instance.IsBufferMarkerSupported() && !force_portable;
    static const bool announced = [&] {
        std::printf("GPU: end-of-pipe labels are written by the GPU (%s; "
                    "BB_GPU_LABELS=0: by a CPU thread after the GPU)\n",
                    marker ? "AMD buffer markers" : "portable Vulkan updates");
        return true;
    }();
    (void)announced;
    if (occlusion) {
        occlusion->WriteBeforeLabel(); // the occlusion results before it (stream order)
    }
    if (!marker) {
        // Core Vulkan transfer commands are forbidden inside a render pass. Preserve command
        // order by ending it here, then restart rendering normally at the next draw.
        scheduler.EndRendering();
        runtime.FlushBarriers();
    }
    // The 64-bit label as two 32-bit end-of-pipe writes, the high half first: whoever sees the
    // new low half (the guest polls that) sees the new high half too.
    scheduler.Record([buffer = target->first->Handle(), offset = target->second, value,
                      num_bytes, marker](vk::CommandBuffer cmdbuf) {
        if (!marker) {
            RecordPortableGpuLabel(cmdbuf, buffer, offset, value, num_bytes);
            return;
        }
        if (num_bytes == 8) {
            cmdbuf.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eBottomOfPipe, buffer,
                                        offset + 4, static_cast<u32>(value >> 32));
        }
        cmdbuf.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eBottomOfPipe, buffer, offset,
                                    static_cast<u32>(value));
    });
    if (!marker) {
        runtime.AccessBuffer(target->first, target->second, num_bytes,
                             vk::PipelineStageFlagBits2::eTransfer,
                             vk::AccessFlagBits2::eTransferWrite);
    }
    BbFreeCheck::NoteGpuWrite(address, num_bytes, value, BbFreeCheck::GpuLabel);
    // A VRAM copy of these bytes gets them too, at its next binding (as for CPU-written labels).
    buffer_cache.NoteLateCommandWrite(address, &value, num_bytes);
    BbStats::gpu_labels.fetch_add(1, std::memory_order_relaxed);
    // In stream order for WAIT_REG_MEM, and the submission policy (HasUnsubmittedSignals).
    if ((submit_coalescer.Enabled() || SubmitLabelsLockfreeWanted()) &&
        PassTasks::tls_signals == nullptr) {
        const u64 now_ns =
            submit_coalescer.Enabled()
                ? static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count())
                : 0u;
        submit_coalescer.RecordGpuLabel(address, value, scheduler.CurrentTick(), now_ns);
    } else {
        SignalAfterGpu([] {}, address, value);
    }
    return true;
}

bool Rasterizer::PipeSignalsEnabled() const {
    static const bool enabled = [] {
        const char* env = bb_env("BB_PIPE_SIGNALS");
        return !env || env[0] != '0';
    }();
    return enabled && UseDrawPipe();
}

bool Rasterizer::PipeSignals() const {
    return PipeSignalsEnabled() && OnStageA();
}

void Rasterizer::SubmitForSignals() {
    FlushPost(); // BB_POST_THREAD: after the draws queued for packing
    if (PipeSignals()) {
        // Decided (and submitted) on the recording thread after this submission's draws and
        // fences: here they may not even be recorded yet.
        static constexpr u8 none = 0;
        RunInOrder(&SubmitForSignalsTask, &none, 0, BbToggle::PipelinedTasks, false);
        return;
    }
    SubmitForSignalsNow();
}

void Rasterizer::SubmitForSignalsNow() {
    const GameVkDirect::DirectProfScope bine_prof{GameVkDirect::DirectProf::SubmitSignals};
    if ((!submit_coalescer.Enabled() && !SubmitLabelsLockfreeWanted()) ||
        local_signal_count.load(std::memory_order_acquire) != 0) {
        BB_SECTION(SignalPublish);
        PublishSignals(); // the end of a guest submission
    }
    static const bool idle_flush = [] {
        const char* env = bb_env("BB_HONEST_IDLE_FLUSH");
        return !env || env[0] != '0';
    }();
    static const u64 idle_backlog = [] {
        const char* env = bb_env("BB_HONEST_IDLE_BACKLOG");
        return env ? std::strtoull(env, nullptr, 10) : u64(64 * 1024);
    }();
    const bool eop_fast = BB_ENV_CACHED_BOOL("BB_EOP_LATENCY_FLUSH", 0);
    if (submit_coalescer.Enabled()) {
        const u64 cur_tick = scheduler.CurrentTick();
        const u64 now_ns =
            static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count());
        if (eop_fast) {
            const u32 cp_mask = BbCp::PeekCpuObservedBoundary();
            if (cp_mask != 0u) {
                submit_coalescer.MarkCpuObservedBoundaryMask(cur_tick, cp_mask);
            }
        }
        const u32 cur_units =
            (game_vk_idle_units_tick == cur_tick) ? game_vk_idle_units : 0u;
        const u32 unsub_labels = submit_coalescer.UnsubmittedGpuLabelCount(cur_tick);
        bool has_cpu_signals = local_signal_count.load(std::memory_order_acquire) != 0;
        if (!has_cpu_signals && submit_coalescer.PendingCpuSignals() != 0) {
            std::scoped_lock lk{gpu_signals_mutex};
            has_cpu_signals = !gpu_signals.empty() && gpu_signals.back().tick >= cur_tick;
        }
        BoundaryInputs in{};
        in.current_tick = cur_tick;
        in.now_ns = now_ns;
        in.recorded_units = cur_units;
        in.unsubmitted_gpu_labels = unsub_labels;
        in.more_queued_submits = BbCp::MoreQueuedSubmitsHint();
        in.has_cpu_signals = has_cpu_signals;
        in.explicit_sync = false;
        in.eop_latency_flush = eop_fast;
        in.cpu_observed_boundary = eop_fast && submit_coalescer.HasCpuObservedBoundary(cur_tick);
        if (idle_flush) {
            in.is_gpu_idle_fn = [this, cur_tick] {
                BB_SECTION(SignalFree);
                if (draw_pipe && DrawPipe::OnStageB() && draw_pipe->Backlog() >= idle_backlog) {
                    return false;
                }
                if (scheduler.IsDirectSubmitEnabled() &&
                    scheduler.DirectPendingBatchCount() == 0ull) {
                    return true;
                }
                return cur_tick > 0 && scheduler.IsFree(cur_tick - 1);
            };
        }
        if (eop_fast) {
            in.is_gpu_draining_fn = [this, cur_tick] {
                BB_SECTION(SignalFree);
                if (draw_pipe && DrawPipe::OnStageB() && draw_pipe->Backlog() >= idle_backlog) {
                    return false;
                }
                if (scheduler.IsDirectSubmitEnabled()) {
                    return scheduler.DirectPendingBatchCount() <= 1ull;
                }
                return cur_tick >= 2 && scheduler.IsFree(cur_tick - 2);
            };
        }
        const FlushDecision decision = submit_coalescer.DecideBoundary(in);
        if (decision.action == FlushAction::Defer) {
            return;
        }
        if (decision.reason == FlushReason::GpuIdle) {
            BbStats::idle_flushes.fetch_add(1, std::memory_order_relaxed);
        } else if (decision.reason == FlushReason::GpuDraining) {
            BbStats::drain_flushes.fetch_add(1, std::memory_order_relaxed);
        }
        if (eop_fast && (decision.reason == FlushReason::GpuIdle ||
                         decision.reason == FlushReason::GpuDraining ||
                         decision.reason == FlushReason::CpuObservedBoundary)) {
            next_flush_is_eop_latency.store(true, std::memory_order_relaxed);
        }
        {
            BB_SECTION(SignalFlush);
            FlushPendingGameVkSpans(true);
            Flush();
        }
        submit_coalescer.OnFlushed(scheduler.CurrentTick(), now_ns);
        return;
    }
    static const bool submit_gaps_cut = bb_env_on("BB_SUBMIT_GAPS_CUT") != 0;
    static const auto interval = std::chrono::microseconds([] {
        const char* env = bb_env("BB_HONEST_FLUSH_US");
        if (env != nullptr) {
            return std::strtoll(env, nullptr, 10);
        }
        return bb_env_on("BB_SUBMIT_GAPS_CUT") ? 8000ll : 2000ll;
    }());
    if (!HasUnsubmittedSignals()) {
        return;
    }
    // BB_HONEST_DRAIN_FLUSH (default on): also at once when the GPU is on the last submission
    // (everything before it finished): it would run dry before the next batch, and the frame's
    // work recorded meanwhile waited for the interval (~1 ms of GPU idle a frame).
    static const bool drain_flush = [] {
        const char* env = bb_env("BB_HONEST_DRAIN_FLUSH");
        return !env || env[0] != '0';
    }();
    const u32 more_queued = eop_fast ? BbCp::MoreQueuedSubmitsHint() : 1u;
    const u32 cpu_boundary_mask = eop_fast ? BbCp::PeekCpuObservedBoundary() : 0u;
    const bool force_cpu_boundary = eop_fast && cpu_boundary_mask != 0u && more_queued == 0u;
    bool gpu_idle, gpu_draining;
    {
        BB_SECTION(SignalFree);
        const bool pipe_ok =
            !draw_pipe || !DrawPipe::OnStageB() || draw_pipe->Backlog() < idle_backlog;
        const u64 cur_tick = scheduler.CurrentTick();
        const bool direct_idle =
            eop_fast && scheduler.IsDirectSubmitEnabled() &&
            scheduler.DirectPendingBatchCount() == 0ull;
        const bool direct_draining =
            eop_fast && scheduler.IsDirectSubmitEnabled() &&
            scheduler.DirectPendingBatchCount() <= 1ull;
        gpu_idle = idle_flush && pipe_ok && (direct_idle || scheduler.IsFree(cur_tick - 1));
        gpu_draining = drain_flush && !gpu_idle && pipe_ok &&
                       (direct_draining || (cur_tick >= 2 && scheduler.IsFree(cur_tick - 2)));
    }
    const auto since_flush = std::chrono::nanoseconds(
        std::chrono::steady_clock::now().time_since_epoch().count() -
        last_flush_ns.load(std::memory_order_relaxed));
    static const bool dgpu_drain_coalesce = DgpuDrainCoalesceWanted(instance.IsIntegrated());
    const bool deck_drain_coalesce = instance.IsIntegrated() && bb_cpu_deck_opt();
    if (gpu_draining && (deck_drain_coalesce || dgpu_drain_coalesce || submit_gaps_cut) &&
        (!eop_fast || more_queued > 0u)) {
        const u32 cur_units =
            (game_vk_idle_units_tick == scheduler.CurrentTick()) ? game_vk_idle_units : 0;
        const auto since_us =
            std::chrono::duration_cast<std::chrono::microseconds>(since_flush).count();
        const bool coalesce = (dgpu_drain_coalesce || submit_gaps_cut)
                                  ? ShouldCoalesceDgpuDrainFlush(cur_units, since_us)
                                  : ShouldCoalesceDrainFlush(cur_units, since_us);
        if (coalesce) {
            gpu_draining = false;
        }
    }
    if (!force_cpu_boundary && !gpu_idle && !gpu_draining && since_flush < interval) {
        return;
    }
    if (gpu_draining) {
        BbStats::drain_flushes.fetch_add(1, std::memory_order_relaxed);
    }
    if (gpu_idle) {
        BbStats::idle_flushes.fetch_add(1, std::memory_order_relaxed);
    }
    if (eop_fast && (force_cpu_boundary || (more_queued == 0u && (gpu_idle || gpu_draining)))) {
        next_flush_is_eop_latency.store(true, std::memory_order_relaxed);
    }
    {
        BB_SECTION(SignalFlush);
        if (eop_fast) {
            FlushPendingGameVkSpans(true);
        }
        Flush();
    }
}

void Rasterizer::FlushForIdleGpu() {
    // BB_IDLE_FLUSH_DRAWS=N (0 off): checked every N draws and dispatches recorded. A guest
    // submission went to the GPU only whole: the GPU, done with the one before, waited while a
    // long one was recorded (inFAMOUS on a Steam Deck: 9 ms a frame of 37). Default 64 on
    // integrated GPUs (measured there); off on discrete ones until measured (a fast GPU is idle
    // more often, and a submission costs the recording thread ~65 us).
    static const u32 every =
        u32(bb_env_int("BB_IDLE_FLUSH_DRAWS", instance.IsIntegrated() ? 64 : 0));
    // Not on a pass worker: a submission from inside a pass would run beside stage B.
    if (every == 0 || !DrawPipe::OnStageB() || DrawPipe::InPassWorker() ||
        ++recorded_since_flush < every) {
        return;
    }
    recorded_since_flush = 0;
    if (!scheduler.IsFree(scheduler.CurrentTick() - 1)) {
        return; // the GPU still has work: the submission ends as before
    }
    BbStats::idle_flushes.fetch_add(1, std::memory_order_relaxed);
    Flush();
}

void Rasterizer::NoteGameVkIdleWork(u32 units) {
    // BB_GAME_VK_IDLE_FLUSH: in BB_GAME_VK_DIRECT the spans are recorded into their own secondaries
    // and executed on the GPU command thread; DrawRecord (and FlushForIdleGpu) never sees them.
    // A long DCB then waits for the guest submission's end while the GPU runs dry (inFAMOUS on a
    // Steam Deck: 20 submissions a frame instead of 40, the GPU idle half the time).
    // Inline fallback draws and dispatches record into the same stream and count too: with the
    // whole frame's geometry rejected they are what the decode spends its time on.
    static const bool idle_flush_counts = GameVkIdleFlushCounts();
    static const bool dgpu_drain_counts = DgpuDrainCoalesceWanted(instance.IsIntegrated());
    static const bool submit_gaps_counts = bb_env_on("BB_SUBMIT_GAPS_CUT") != 0;
    const bool coalesce_counts =
        submit_coalescer.Enabled() || dgpu_drain_counts || submit_gaps_counts;
    // The draw pipe (not used in a direct run, but a combination must not race) records on
    // stage B; a secondary capture must not be ended by a submission from inside it either.
    if ((!idle_flush_counts && !coalesce_counts) || UseDrawPipe() || DrawPipe::InPassWorker() ||
        scheduler.InSecondary()) {
        return;
    }
    const u64 tick = scheduler.CurrentTick();
    if (tick != game_vk_idle_units_tick) {
        // A submission went out since the last unit: what it carried is not part of this tick.
        game_vk_idle_units_tick = tick;
        game_vk_idle_units = 0;
        game_vk_idle_next_check = 0;
    }
    game_vk_idle_units = std::min<u32>(game_vk_idle_units + units, 1u << 20);
    if (idle_flush_counts) {
        FlushForIdleGpuGameVk();
    }
}

void Rasterizer::FlushForIdleGpuGameVk() {
    static const bool enabled = GameVkIdleFlushCounts();
    // With the draw pipe (BB_DRAW_PIPE=1 in a direct run) stage B records and submits by itself;
    // a second producer here would only contend with it.
    if (!enabled || UseDrawPipe()) {
        return;
    }
    static const GameVkIdleFlushPolicy policy = GameVkIdleFlushConfig();
    if (!policy.Active()) {
        return; // BB_GAME_VK_IDLE_FLUSH_DRAWS=0: never
    }
    if (game_vk_idle_next_check == 0) {
        game_vk_idle_next_check = policy.draws;
    }
    // Asking the driver is an ioctl (throttled internally too): probe once per half interval,
    // whatever the span rate of the decode. A busy answer does not drop the accumulated volume.
    if (game_vk_idle_units < game_vk_idle_next_check) {
        return;
    }
    game_vk_idle_next_check = policy.RetryAt(game_vk_idle_units);
    // The command processor's stream only: another thread's submission would order its work
    // against this one's (FlushPendingGameVkSpans refuses those threads as well).
    if (liverpool != nullptr &&
        std::this_thread::get_id() != liverpool->GetGpuCommandProcessorThread()) {
        return;
    }
    BbStats::game_vk_idle_checks.fetch_add(1, std::memory_order_relaxed);
    const u64 tick = scheduler.CurrentTick();
    if (scheduler.IsFree(tick - 1)) {
        // The GPU has run dry: hand everything over now.
        game_vk_idle_units = 0;
        game_vk_idle_next_check = policy.draws;
        BbStats::game_vk_idle_flushes.fetch_add(1, std::memory_order_relaxed);
    } else if (tick >= 2 && policy.CapReached(game_vk_idle_units) &&
               scheduler.IsFree(tick - 2)) {
        // The previous tick still runs but the one before it is done: start a new, bounded tick
        // instead of letting this one grow into a 40 ms submission (the GPU keeps 1-2 in flight).
        game_vk_idle_units = 0;
        game_vk_idle_next_check = policy.draws;
        BbStats::game_vk_idle_caps.fetch_add(1, std::memory_order_relaxed);
    } else {
        // The GPU still has work: the run goes out with the next submission as before, but the
        // volume stays counted and the next probe comes half an interval later.
        BbStats::game_vk_idle_busy.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // Everything recorded since the last submission goes out, pending run or not (the run may
    // already sit in the scheduler's stream after a pass change).
    // The submission closes the run's pass, as every submission boundary does. The next span of
    // the same attachments begins again from its own state: the colour clears the opening span
    // consumed are gone from that state, and a pass that really asks for a clear must get one.
    // Mixed passes and a carried occlusion scope go through the same suspend/resume the ordinary
    // submission boundary already uses.
    FlushPendingGameVkSpans(true);
    Flush();
}

bool Rasterizer::PendingSignalValue(VAddr address, u64& value) {
    if (submit_coalescer.Enabled() || SubmitLabelsLockfreeWanted()) {
        auto* const semaphore = scheduler.GetWorkSemaphore();
        const u64 completed_tick = semaphore ? semaphore->KnownGpuTick() : 0u;
        u64 gpu_val = 0;
        u64 gpu_tick = 0;
        const bool has_gpu =
            submit_coalescer.LookupLatestGpuLabel(address, completed_tick, gpu_val, &gpu_tick);
        if (submit_coalescer.PendingCpuSignals() == 0) {
            if (has_gpu) {
                value = gpu_val;
                return true;
            }
            return false;
        }
        std::scoped_lock lk{gpu_signals_mutex};
        for (auto it = gpu_signals.rbegin(); it != gpu_signals.rend(); ++it) {
            if (it->label == address) {
                if (!has_gpu || it->tick >= gpu_tick) {
                    value = it->value;
                    return true;
                }
                break;
            }
        }
        if (has_gpu) {
            value = gpu_val;
            return true;
        }
        return false;
    }
    std::scoped_lock lk{gpu_signals_mutex};
    for (auto it = gpu_signals.rbegin(); it != gpu_signals.rend(); ++it) {
        if (it->label == address) {
            value = it->value;
            return true;
        }
    }
    return false;
}

void Rasterizer::GpuSignalLoop(std::stop_token token) {
    Common::SetCurrentThreadName("bb:GpuSignals");
    auto* semaphore = scheduler.GetWorkSemaphore();
    const vk::Semaphore handle = semaphore->Handle();
    u64 poked_unsubmitted_tick = 0;
    while (!token.stop_requested()) {
        u64 tick = 0;
        {
            std::unique_lock lk{gpu_signals_mutex};
            if (!gpu_signals_cv.wait(lk, token, [this] { return !gpu_signals.empty(); })) {
                return;
            }
            tick = gpu_signals.front().tick;
        }
        // Bounded waits: the tick may not be submitted yet (the GPU command thread submits it
        // when it runs out of work), and a stop request must be seen.
        vk::SemaphoreWaitInfo wait_info{};
        wait_info.semaphoreCount = 1;
        wait_info.pSemaphores = &handle;
        wait_info.pValues = &tick;
        const auto wait_start = std::chrono::steady_clock::now();
        bool watchdog_ran = false;
        auto last_poke = wait_start - std::chrono::seconds(1);
        if (BB_ENV_CACHED_BOOL("BB_EOP_LATENCY_FLUSH", 0) && tick > scheduler.SubmittedTick()) {
            if (tick < scheduler.CurrentTick()) {
                scheduler.WakeDirectSubmit();
            } else if (poked_unsubmitted_tick != tick && liverpool != nullptr) {
                poked_unsubmitted_tick = tick;
                last_poke = wait_start;
                if (PipeSignalsEnabled()) {
                    liverpool->SendLightCommand([this] { RequestSignalFlush(); });
                } else {
                    liverpool->SendLightCommand([this, tick] { FlushToTick(tick); });
                }
            }
        }
        while (!token.stop_requested()) {
            constexpr u64 kPollNs = 2'000'000;
            const vk::Result wait_rc = instance.GetDevice().waitSemaphores(&wait_info, kPollNs);
            if (wait_rc == vk::Result::eSuccess) {
                break;
            }
            const auto now = std::chrono::steady_clock::now();
            if (wait_rc == vk::Result::eTimeout && !scheduler.IsSubmitted(tick) &&
                now - last_poke >= std::chrono::milliseconds(50)) {
                last_poke = now;
                if (PipeSignalsEnabled()) {
                    liverpool->SendLightCommand([this] { RequestSignalFlush(); });
                } else {
                    liverpool->SendCommand([this] { Flush(); });
                }
            }
            if (wait_rc == vk::Result::eErrorDeviceLost) {
                Breadcrumbs::ReportDeviceLost("waiting for the GPU");
                UNREACHABLE_MSG("GPU device lost during semaphore wait");
            }
            if (!watchdog_ran && now - wait_start > std::chrono::seconds(10)) {
                watchdog_ran = true;
                GpuWatchdog(tick);
            }
        }
        semaphore->Refresh();
        const u64 known_tick = semaphore->KnownGpuTick();
        submit_coalescer.OnTickCompleted(known_tick);
        BbTimeline::Note(BbTimeline::GpuDone, known_tick);
        while (true) {
            std::function<void()> signal;
            {
                std::scoped_lock lk{gpu_signals_mutex};
                if (gpu_signals.empty() || !semaphore->IsFree(gpu_signals.front().tick)) {
                    break;
                }
                signal = std::move(gpu_signals.front().signal);
                // Kept queued while it runs: PendingSignalValue still sees the fence.
            }
            signal();
            std::scoped_lock lk{gpu_signals_mutex};
            gpu_signals.pop_front();
            submit_coalescer.SetPendingCpuSignals(static_cast<u32>(gpu_signals.size()));
        }
    }
}

void Rasterizer::GpuWatchdog(u64 tick) {
    auto* semaphore = scheduler.GetWorkSemaphore();
    semaphore->Refresh();
    const u64 done = semaphore->KnownGpuTick(), recording = scheduler.CurrentTick();
    if (tick < recording && !scheduler.IsSubmitted(tick)) {
        // Handed over but not given to the queue yet: its ordered submit task waits (copies,
        // earlier tasks). The GPU is idle; the port's threads wait for each other.
        std::printf("GPU watchdog: submission %llu recorded but not handed to the queue after 10 s "
                    "(the GPU finished %llu, recording %llu, handed out %llu): the port's threads "
                    "are waiting for each other\n",
                    (unsigned long long)tick, (unsigned long long)done,
                    (unsigned long long)recording, (unsigned long long)scheduler.SubmittedTick());
    } else if (tick < recording) {
        std::printf("GPU watchdog: submission %llu not finished after 10 s (the GPU finished %llu, "
                    "recording %llu): the GPU is stuck\n",
                    (unsigned long long)tick, (unsigned long long)done, (unsigned long long)recording);
        buffer_cache.ReportArenaBinds();
        Breadcrumbs::ReportStuck("submitted work not finished in 10 s");
    } else {
        std::printf("GPU watchdog: waited 10 s for submission %llu, not submitted yet (the GPU finished "
                    "%llu, recording %llu, draw pipe backlog %llu bytes): the port's threads are "
                    "waiting for each other\n",
                    (unsigned long long)tick, (unsigned long long)done, (unsigned long long)recording,
                    (unsigned long long)(draw_pipe ? draw_pipe->Backlog() : 0));
    }
    // What the port waits for: the running ordered submission's stage, the oldest ordered chunk
    // still waiting for its recording, the owner of submit_mutex, and the host copies. With
    // BB_GPU_WATCHDOG_STACKS=1 every thread's stack follows (the loader's SIGUSR2 dump), so the
    // thread that keeps the task out is named with its frames.
    static const bool bine_watchdog_diag = WatchdogDiagEnabled();
    if (bine_watchdog_diag) {
        std::printf("%s", scheduler.DescribeOrdered().c_str());
        std::printf("  submit_mutex: %s\n", Scheduler::submit_mutex.Describe().c_str());
        // The present queue is the graphics queue (Instance::GetPresentQueue), so a driver blocked
        // in vkQueuePresentKHR keeps the submitting task out through this mutex: this names that
        // call instead of only its stage.
        std::printf("  queue mutex: %s\n", QueueMutex().Describe().c_str());
        std::printf("  host copies pending: %zu\n", BbCopy::Pending());
        std::fflush(stdout);
        static std::atomic<u32> bine_dumps{0};
        if (bine_dumps.fetch_add(1, std::memory_order_relaxed) < 3) {
            DumpAllThreadStacks("gpu watchdog");
        }
    }
    std::fflush(stdout);
}

} // namespace Vulkan

namespace Vulkan {
void Rasterizer::WaitPreviousFrame() {
    static u64 previous = 0;
    auto* semaphore = scheduler.GetWorkSemaphore();
    const u64 now = scheduler.CurrentTick();
    if (previous != 0 && previous < now) {
        semaphore->Wait(previous);
    }
    previous = scheduler.Flush(); // this frame's commands go to the GPU, their tick is the next wait
}
} // namespace Vulkan
