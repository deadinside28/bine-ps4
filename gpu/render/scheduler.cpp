// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_timeline.h"
#include "shim/bb_env.h"
#include "render/game_vk_recorder.h"
#include "render/multi_draw.h"
#include "render/pass_mt.h"
#include "render/pass_pool.h"
#include "render/pass_trace.h"
#include "render/scheduler.h"
#include "buffers/buffer.h"
#include "render/v2_ready.h"
#include "render/submit_coalescer.h"
#include "render/v2_set_skip.h"
#include "render/vk_game_secondaries.h"
#include "render/vk_low_latency.h"
#include "render/worker_command_stream.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <execinfo.h>
#include <fmt/format.h>
#include <set>
#include <tuple>
#include <string>
#include <unordered_map>
#include <utility>

#include <dlfcn.h>
#include <execinfo.h>
#include <unistd.h>

#include "bbport_copy.h"
#include "bbport_sections.h"
#include "bbport_threads.h"
#include "bbport_toggles.h"
#include "bbport_wait_trace.h"
#include "common/thread.h"
#include "render/vk_gpu_profiler.h"
#include "vulkan/instance.h"

namespace Vulkan {

SubmitMutex Scheduler::submit_mutex;

u64 Scheduler::NowNs() noexcept {
    return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count());
}

void Scheduler::NoteOrderedStage(u32 bine_stage, u64 bine_tick) noexcept {
    if (!WatchdogDiagEnabled()) {
        return;
    }
    ordered_stage_since_ns.store(NowNs(), std::memory_order_relaxed);
    ordered_tick.store(bine_tick, std::memory_order_relaxed);
    ordered_tid.store(u32(gettid()), std::memory_order_relaxed);
    ordered_stage.store(bine_stage, std::memory_order_release);
}

namespace {
// ProducerScope state of this thread: the producer function it is in (any scheduler).
thread_local const char* producer_scope_where = nullptr;
std::atomic<u32> producer_reports{0};

/// Names a thread of this process (its comm).
std::string ThreadName(u32 tid) {
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/task/%u/comm", tid);
    std::string name = "?";
    if (FILE* file = std::fopen(path, "r")) {
        char buffer[32]{};
        if (std::fgets(buffer, sizeof(buffer), file)) {
            name = buffer;
            if (!name.empty() && name.back() == '\n') {
                name.pop_back();
            }
        }
        std::fclose(file);
    }
    return name;
}

void ReportProducer(const char* what, u32 other, const char* other_where, const char* where) {
    if (producer_reports.fetch_add(1, std::memory_order_relaxed) >= 8) {
        return;
    }
    const u32 self = u32(gettid());
    std::fprintf(stderr,
                 "Scheduler: %s: thread %u (%s) entering %s while thread %u (%s) is in %s\n",
                 what, self, ThreadName(self).c_str(), where, other, ThreadName(other).c_str(),
                 other_where ? other_where : "?");
    void* frames[24];
    const int depth = backtrace(frames, 24);
    backtrace_symbols_fd(frames, depth, 2);
}
} // namespace

void Scheduler::ProducerScope::Enter(const char* where) noexcept {
    previous_where = producer_scope_where;
    static thread_local const u32 tid = u32(gettid());
    producer_scope_where = where;
    u32 expected = 0;
    if (scheduler.producer_tid.compare_exchange_strong(expected, tid,
                                                       std::memory_order_acq_rel)) {
        outer = true;
        scheduler.producer_where.store(where, std::memory_order_relaxed);
        return;
    }
    if (expected != tid) {
        ReportProducer("CONCURRENT recording", expected,
                       scheduler.producer_where.load(std::memory_order_relaxed), where);
    }
}

void Scheduler::ProducerScope::Leave() noexcept {
    producer_scope_where = previous_where;
    if (outer) {
        scheduler.producer_tid.store(0, std::memory_order_release);
    }
}

namespace {

/// Vulkan recording threads: BB_VK_RECORD_THREADS, else 2 from 8 hardware threads and 3
/// from 12. One thread records ~75% of a core at 200 FPS (4 cores / 8 threads); the segments
/// let the stream use more than one.
u32 RecordingThreadCount() {
    if (const char* env = bb_env("BB_VK_RECORD_THREADS")) {
        return std::clamp(std::atoi(env), 1, 8);
    }
    const unsigned available = BbThreads::Available();
    if (bb_cpu_deck_opt() && available <= 8 && GameVkDirect::Enabled()) {
        return 1;
    }
    return available >= 12 ? 3 : available >= 8 ? 2 : 1;
}

vk::CommandBuffer BeginCommandBuffer(CommandPool& pool) {
    const vk::CommandBuffer cmdbuf = pool.Commit();
    Check(cmdbuf.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit}));
    if (DynCheck::Enabled()) {
        DynCheck::Begin(cmdbuf);
    }
    return cmdbuf;
}

/// BB_INTERNAL_CRUMBS: writes the two markers naming the end of a command stream (a submission
/// segment) before it is ended, so a hang at a submission boundary names the boundary instead of
/// the last draw. The id is noted by the producer when the end is enqueued (NoteStreamEndId), not
/// here: this may run later on the recording thread, after the producer noted the next segment's
/// commands, and the report expects the ids in recording order.
void MarkCommandStreamEnd(vk::CommandBuffer cmdbuf, u32 stream, u32 id) {
    if (id == 0) {
        return;
    }
    Breadcrumbs::Mark(cmdbuf, stream, id, false);
    Breadcrumbs::Mark(cmdbuf, stream, id, true);
}

} // namespace

Scheduler::Scheduler(const Instance& instance, bool threaded_recording)
    : instance{instance}, submit_order{bb_env_on("BB_SUBMIT_ORDER") != 0},
      work_semaphore{instance}, command_pool{instance, &work_semaphore} {
    crumb_stream = Breadcrumbs::NewStream(
        instance, threaded_recording ? "draws: game and presenter" : "presentation");
    if (threaded_recording && DirectSubmitEnabled()) {
        direct_submit_mode = true;
        InitDirectSubmitPool();
    } else if (threaded_recording && !bb_env_off("BB_VK_RECORD_THREAD")) {
        // BB_VK_RECORD_THREAD=0 records on the calling thread.
        S().record_chunk = AcquireChunk();
        S().ordered_chunk = AcquireChunk();
        // A segment of ~256 KiB of closures is ~240 draws: a frame of ~700 draws gives each
        // recording thread one or two segments, and the render passes a cut reopens stay few.
        // On inFAMOUS's ~12,000-draw bridge, 64 KiB made ~73 vkQueueSubmit ioctls a frame;
        // render-pass cuts (BB_PASS_MT) and this size cut the kernel time ~4x.
        const char* segment_kb = bb_env("BB_VK_SEGMENT_KB");
        split_bytes = size_t(segment_kb ? std::max(1, std::atoi(segment_kb)) : 256) * 1024;
        const u32 count = RecordingThreadCount();
        for (u32 i = 0; i < count; ++i) {
            auto worker = std::make_unique<Worker>();
            if (i == 0) {
                worker->pool = &command_pool;
            } else {
                worker->own_pool = std::make_unique<CommandPool>(instance, &work_semaphore);
                worker->pool = worker->own_pool.get();
            }
            workers.push_back(std::move(worker));
        }
        for (u32 i = 0; i < count; ++i) {
            workers[i]->thread =
                std::jthread(std::bind_front(&Scheduler::RecorderThread, this), i);
        }
        std::printf("GPU: %u Vulkan recording thread%s, segments of %zu KiB\n", count,
                    count == 1 ? "" : "s", split_bytes / 1024);
    }
    // bbport BB_ASYNC_SUBMIT (default on; 0: off): submissions go out from the recording threads
    // once their segments are recorded, instead of this thread waiting for them (~65 us each).
    if (!workers.empty()) {
        const char* async = bb_env("BB_ASYNC_SUBMIT");
        async_submit = !async || async[0] != '0';
        if (async_submit) {
            std::printf("GPU: submissions go out from the recording threads (BB_ASYNC_SUBMIT)\n");
        }
    }
    if (!direct_submit_mode) {
        AllocateWorkerCommandBuffers();
    }
    priority_ops_thread = std::jthread(std::bind_front(&Scheduler::PriorityOpsThread, this));
}

Scheduler::~Scheduler() {
    if (direct_submit_mode) {
        ShutdownDirectSubmitPool();
    } else if (!workers.empty()) {
        SyncRecording();
        for (auto& worker : workers) {
            worker->thread.request_stop(); // wakes its wait on worker->cv
        }
        for (auto& worker : workers) {
            worker->thread.join();
        }
    }
    VkGameSecondaries::ReleaseScheduler(*this);
}

MultiDrawState& Scheduler::GetMultiDrawState() {
    if (!S().multi_draw_state) [[unlikely]] {
        S().multi_draw_state = std::make_unique<MultiDrawState>();
    }
    return *S().multi_draw_state;
}

bool Scheduler::ClearNormEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_SCHED_CLEAR_NORM");
    return enabled;
}

bool Scheduler::MixedPasses() const noexcept {
    return GameVkDirect::Enabled() && GameVkDirect::MixedPassEnabled() &&
           instance.HasMaintenance7();
}

bool Scheduler::KeepUnusedColorPassEnabled() noexcept {
    static const bool on = !bb_env_off("BB_SCHED_KEEP_UNUSED_COLOR_PASS");
    return on;
}

bool Scheduler::HasOpenWritableColorPassWithDepth(vk::ImageView depth_view) const noexcept {
    if (!KeepUnusedColorPassEnabled() || !S().is_rendering || S().secondary ||
        !S().pass_inline_contents || !depth_view || !instance.HasDynamicRenderingUnusedAttachments()) {
        return false;
    }
    const RenderState& cur = S().render_state;
    if (cur.num_color_attachments == 0 || cur.depth_stencil_attachment.image_view != depth_view) {
        return false;
    }
    bool any_live_color = false;
    for (u32 i = 0; i < cur.num_color_attachments; ++i) {
        if (cur.color_attachments[i].image_view) {
            any_live_color = true;
            break;
        }
    }
    if (!any_live_color) {
        return false;
    }
    const vk::ImageLayout layout = cur.depth_stencil_attachment.image_layout;
    return layout == vk::ImageLayout::eDepthStencilAttachmentOptimal ||
           layout == vk::ImageLayout::eDepthAttachmentOptimal;
}

bool Scheduler::CanKeepOpenColorPassForDepthOnly(const RenderState& new_state) const noexcept {
    if (!KeepUnusedColorPassEnabled() || !S().is_rendering || S().secondary ||
        !S().pass_inline_contents || !instance.HasDynamicRenderingUnusedAttachments()) {
        return false;
    }
    const bool allow_null_color_slots =
        instance.IsDynamicColorWriteMaskSupported() && GameVkDirect::TmaskInPassEnabled();
    return IsCompatibleUnusedColorDepthState(S().render_state, new_state, allow_null_color_slots);
}

void Scheduler::BeginRendering(const RenderState& state) {
    // VK_KHR_maintenance7 + BB_GAME_VK_DIRECT_MIXED_PASS: a game span's executeCommands may join
    // a pass opened by an inline draw (and the other way around) instead of breaking it. The
    // instance then carries CONTENTS_INLINE and CONTENTS_SECONDARY together.
    const bool mixed_pass = MixedPasses();
    if (S().secondary) [[unlikely]] {
        // BB_VK_GAME_SECONDARIES: the primary already has this pass open (the recording of the
        // secondary runs inside it); a different pass cannot be opened from a
        // RENDER_PASS_CONTINUE secondary, so the capture is abandoned.
        if (S().is_rendering && SameOpenState(S().render_state, state)) {
            return;
        }
        VkGameSecondaries::NoteAbort(VkGameSecondaries::AbortReason::PassBegin);
        S().secondary_abort = true;
        return;
    }
    if (S().is_rendering && !S().next_pass_secondary && CanKeepOpenColorPassForDepthOnly(state)) {
        return;
    }
    if (S().is_rendering && SameOpenState(S().render_state, state)) {
        // The same state may need another contents mode than the open instance has: a game
        // span's executeCommands needs a secondary-contents pass and an inline draw cannot
        // enter one. Close the instance and reopen in the requested mode; its attachments
        // already hold the pass's content, so the reopen loads (never clears). A mixed instance
        // (both contents bits) accepts either, so it stays open.
        const bool want_secondary = S().next_pass_secondary;
        S().next_pass_secondary = false;
        if ((S().pass_inline_contents && S().pass_secondary_contents) ||
            S().pass_secondary_contents == want_secondary) {
            return;
        }
        EndRendering();
        S().resume_rendering = true;
        S().next_pass_secondary = want_secondary;
    }
    render_pass_serial.fetch_add(1, std::memory_order_relaxed);
    // The pass consumes its clears when it begins; the stored open state drops them
    // (BB_SCHED_CLEAR_NORM), so the resume compare and the stored state use the caller's state
    // put through the same normalization. The attachments and clear values still come from the
    // original `state`: only a real begin clears.
    const RenderState norm = OpenState(state);
    // A cut of the command stream (MaybeSplit) closed this render pass: it goes on in the next
    // command buffer, its attachments not cleared again.
    const bool resume = S().resume_rendering && !S().is_rendering && S().render_state == norm;
    if (!S().is_rendering && S().render_state == norm && S().pass_end_caller) {
        // Approximate bytes stored and loaded again: 4 per colour texel, 5 per depth/stencil.
        const u64 texels = u64(state.width) * state.height * std::max<u16>(state.num_layers, 1);
        const u64 bytes = 2 * texels *
                          (4ull * state.num_color_attachments +
                           (state.depth_stencil_attachment.image_view ? 5ull : 0ull));
        TracePassBreak(S().pass_end_caller, bytes);
    }
    if (PassMt::Enabled()) {
        PassMt::NotePass();
    }
    if (PassPool::CensusEnabled()) {
        PassPool::NoteVulkanPass();
    }
    S().resume_rendering = false;
    // A new render state starts from the caller's request only: the previous state's contents
    // bit must not leak into it. A cut's resume of the same state keeps the bit (its
    // executeCommands may land in the resumed segment, and such a pass may hold nothing else).
    const bool secondary_contents =
        S().next_pass_secondary || (resume && S().pass_secondary_contents);
    EndRendering();
    // BB_PASS_MT: the previous pass closed; it is handed over whole and the new one starts in a
    // fresh segment (MaybeSplit deferred its cut here). Draws cut earlier, before their dynamic
    // state (CutPendingSegmentBeforePass); this covers the other BeginRendering callers. Before
    // CarrySuspend(false): a cut resumes a non-pass carried scope there, and ending it first keeps
    // that occlusion segment from spanning the new pass's vkCmdBeginRendering.
    CutPendingSegmentBeforePass();
    CarrySuspend(false);
    S().is_rendering = true;
    S().render_state = norm;
    // The bit is part of the pass: a cut that closes and re-opens it (resume) must keep it, or
    // the secondary's executeCommands would sit in a pass begun without it.
    S().pass_secondary_contents = secondary_contents;
    S().next_pass_secondary = false;
    if (mixed_pass) {
        // The instance accepts both kinds of contents: inline draws stay, and a game span's
        // executeCommands joins it without a pass break.
        S().pass_inline_contents = true;
        S().pass_secondary_contents = true;
        S().next_pass_secondary = false;
    } else {
        S().pass_inline_contents = !secondary_contents;
    }

    // Owned by the recorded closure (it may run later, on a recording thread).
    // `ColorSlots` leaves the 512-byte color attachment array uninitialized until `[0 .. N)` are
    // written below, avoiding full 8-MRT zero-initialization on every render pass begin.
    struct Pass {
        struct ColorSlots {
            ColorSlots() noexcept {}
            alignas(vk::RenderingAttachmentInfo)
                std::array<std::byte, 8 * sizeof(vk::RenderingAttachmentInfo)> raw;
            vk::RenderingAttachmentInfo& operator[](u32 i) noexcept {
                return reinterpret_cast<vk::RenderingAttachmentInfo*>(raw.data())[i];
            }
            const vk::RenderingAttachmentInfo* data() const noexcept {
                return reinterpret_cast<const vk::RenderingAttachmentInfo*>(raw.data());
            }
        } colors;
        vk::RenderingAttachmentInfo depth;
        vk::RenderingAttachmentInfo stencil;
        vk::RenderingInfo info;
        void Begin(vk::CommandBuffer cmdbuf) {
            info.pColorAttachments = colors.data();
            info.pDepthAttachment = info.pDepthAttachment ? &depth : nullptr;
            info.pStencilAttachment = info.pStencilAttachment ? &stencil : nullptr;
            cmdbuf.beginRendering(info);
        }
    } pass{};
    const bool ro_store_none = GameVkDirect::VkReadonlyStoreNoneEnabled();
    auto& contents_tracker = GameVkDirect::GlobalAttachmentContentsTracker();
    for (u32 i = 0; i < state.num_color_attachments; ++i) {
        const auto& color = state.color_attachments[i];
        const bool writable =
            bool(color.image_view) &&
            GameVkDirect::IsColorAttachmentWritableInLayout(color.image_layout);
        const bool has_defined =
            (resume || !color.image_view)
                ? true
                : contents_tracker.ConsumeViewDefinedContents(
                      color.image_view, writable || bool(color.is_clear));
        pass.colors[i] = {
            .imageView = color.image_view,
            .imageLayout = color.image_layout,
            .loadOp = GameVkDirect::SelectAttachmentLoadOp(
                bool(color.is_clear), resume, has_defined, writable, ro_store_none),
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = {.color = {.uint32 = color.clear_value}},
        };
    }
    const auto& ds = state.depth_stencil_attachment;
    const bool d_writable =
        ds.has_depth && bool(ds.image_view) &&
        GameVkDirect::IsDepthAspectWritableInLayout(ds.image_layout);
    const bool s_writable =
        ds.has_stencil && bool(ds.image_view) &&
        GameVkDirect::IsStencilAspectWritableInLayout(ds.image_layout);
    const bool ds_has_defined =
        (resume || !ds.image_view || (!ds.has_depth && !ds.has_stencil))
            ? true
            : contents_tracker.ConsumeViewDefinedContents(
                  ds.image_view,
                  d_writable || s_writable || bool(ds.depth_clear) || bool(ds.stencil_clear));
    const auto ds_store_ops =
        GameVkDirect::SelectDepthStencilStoreOps(ds.image_layout, ro_store_none);
    pass.depth = {
        .imageView = ds.image_view,
        .imageLayout = ds.image_layout,
        .loadOp = GameVkDirect::SelectAttachmentLoadOp(
            bool(ds.depth_clear), resume, ds_has_defined, d_writable, ro_store_none),
        .storeOp = ds_store_ops.depth,
        .clearValue = {.depthStencil = {.depth = std::bit_cast<float>(ds.clear_value[0])}},
    };
    pass.stencil = pass.depth;
    pass.stencil.loadOp = GameVkDirect::SelectAttachmentLoadOp(
        bool(ds.stencil_clear), resume, ds_has_defined, s_writable, ro_store_none);
    pass.stencil.storeOp = ds_store_ops.stencil;
    pass.stencil.clearValue = vk::ClearValue{.depthStencil = {.stencil = ds.clear_value[1]}};
    pass.info = {
        .flags = mixed_pass ? (vk::RenderingFlagBits::eContentsInlineKHR |
                               vk::RenderingFlagBits::eContentsSecondaryCommandBuffers)
                            : S().pass_secondary_contents
                                  ? vk::RenderingFlags{
                                        vk::RenderingFlagBits::eContentsSecondaryCommandBuffers}
                                  : vk::RenderingFlags{},
        .renderArea = {{0, 0}, {state.width, state.height}},
        .layerCount = state.num_layers,
        .colorAttachmentCount = state.num_color_attachments,
        .pDepthAttachment = ds.has_depth ? &pass.depth : nullptr,
        .pStencilAttachment = ds.has_stencil ? &pass.stencil : nullptr,
    };
    const bool any_prelude_enabled = PassPreludeEnabled() || CopyShaderPreludeEnabled();
    if (direct_submit_mode) {
        direct_prelude_open = any_prelude_enabled && tls_stream == nullptr &&
                              direct_records_in_batch == 0 && active_direct_batch != nullptr &&
                              active_direct_batch->ordered_cbs.empty();
    } else if (any_prelude_enabled && !workers.empty() && !direct_mode && tls_stream == nullptr &&
               !BbToggle::Disabled(BbToggle::ThreadedRecording)) {
        // BB_PASS_PRELUDE: a slot before vkCmdBeginRendering for what the pass cannot hold (deferred
        // recording on the main stream only: its chunks wait until the pass ends, KickRecording).
        auto prelude = std::make_shared<PassPrelude>();
        S().prelude = prelude;
        Record([prelude = std::move(prelude)](vk::CommandBuffer cmdbuf) {
            if (prelude->commands.empty()) {
                return;
            }
            for (auto& command : prelude->commands) {
                command(vk::CommandBuffer{cmdbuf});
            }
            const vk::MemoryBarrier2 barrier =
                GameVkDirect::VkNarrowBarriersEnabled()
                    ? GameVkDirect::MakeNarrowPrePassBarrier()
                    : vk::MemoryBarrier2{
                          .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                          .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
                          .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                          .dstAccessMask = vk::AccessFlagBits2::eMemoryRead |
                                           vk::AccessFlagBits2::eMemoryWrite,
                      };
            cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
        });
    }
    const bool pass_crumb = Breadcrumbs::Enabled() && !Breadcrumbs::DrawCrumbsEnabled();
    u32 crumb_id = 0;
    if (pass_crumb) {
        Breadcrumbs::Crumb crumb{.name = "render pass"};
        if (GameVkPassTrace::Enabled()) {
            // BB_PASS_TRACE: the GPU hangs at a pass begin; keep what it was recorded with.
            Breadcrumbs::PassTrace trace{};
            GameVkPassTrace::Describe(state, resume, mixed_pass, secondary_contents, trace);
            crumb.pass_info = Breadcrumbs::NotePass(trace);
        }
        crumb_id = Breadcrumbs::Note(crumb_stream, crumb);
    }
    S().pass_crumb_id = crumb_id;
    const u32 stream = crumb_stream;
    const bool ready_host_barrier =
        V2Ready::ShouldEmitPassHostBarrier(!instance.IsIntegrated());
    if (workers.empty()) {
        if (direct_submit_mode) {
            if (!current_cmdbuf) [[unlikely]] {
                EnsureDirectMainOpen();
            }
            ++direct_records_in_batch;
        }
        if (ready_host_barrier) {
            const vk::MemoryBarrier2 host_barrier = V2Ready::MakeReadyHostWriteBarrier();
            current_cmdbuf.pipelineBarrier2(
                {.memoryBarrierCount = 1, .pMemoryBarriers = &host_barrier});
        }
        if (crumb_id) {
            Breadcrumbs::Mark(current_cmdbuf, stream, crumb_id, false);
        }
        pass.Begin(current_cmdbuf);
    } else {
        Record([pass, stream, crumb_id, ready_host_barrier](vk::CommandBuffer cmdbuf) mutable {
            if (ready_host_barrier) {
                const vk::MemoryBarrier2 host_barrier = V2Ready::MakeReadyHostWriteBarrier();
                cmdbuf.pipelineBarrier2(
                    {.memoryBarrierCount = 1, .pMemoryBarriers = &host_barrier});
            }
            if (crumb_id) {
                Breadcrumbs::Mark(cmdbuf, stream, crumb_id, false);
            }
            pass.Begin(cmdbuf);
        });
    }
    CarryResume(true);
    InvalidatePassDedup();
}

bool Scheduler::BeginSecondary(vk::CommandBuffer cmdbuf) {
    // A carried scope (an occlusion segment) records its query commands around the pass
    // instance itself; the instance reopened for a secondary may hold only the secondary.
    if (S().secondary || !S().is_rendering || S().prelude || direct_prelude_open ||
        S().prelude_capture || (S().carried_scope != nullptr && S().carried_scope->QueryActive())) {
        return false;
    }
    S().secondary_cmdbuf = cmdbuf;
    S().secondary = true;
    S().secondary_abort = false;
    // A secondary does not inherit dynamic state: the first draw emits all of it. A set 0 that
    // a discarded capture memoized must not be skipped when the inline replay draws.
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    V2SetSkip::Invalidate();
    return true;
}

bool Scheduler::EndSecondary(const RenderState& state) {
    if (!S().secondary) {
        return false;
    }
    const bool ok = !S().secondary_abort;
    S().secondary = false;
    S().secondary_cmdbuf = vk::CommandBuffer{};
    S().secondary_abort = false;
    // The secondary's commands do not describe the primary's state: the pass the primary has
    // open continues (a failed capture may have ended it in the tracker).
    S().is_rendering = true;
    S().render_state = OpenState(state);
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    // A refused draw may have memoized its descriptor sets in the discarded secondary; the
    // inline replay of the same pass must write them again.
    V2SetSkip::Invalidate();
    return ok;
}

void Scheduler::ReopenForSecondaries(vk::CommandBuffer secondary) {
    ASSERT(S().is_rendering && !S().secondary);
    const RenderState state = S().render_state;
    // Close the instance that holds the opening inline draw; the logical pass goes on in a new
    // one. eLoad, not the state's clear ops: the attachments already hold the pass's content.
    EndRendering();
    S().resume_rendering = true;
    SetNextPassSecondaryContents(true);
    BeginRendering(state);
    Record([secondary](vk::CommandBuffer cmdbuf) { cmdbuf.executeCommands(secondary); });
    EndRendering();
    // The secondary's commands do not describe the primary's tracker: the next inline draw must
    // emit its dynamic state and descriptor sets again instead of skipping them.
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    V2SetSkip::Invalidate();
    // The next draw of this pass (ordinary, not replayed) must not clear what it already holds.
    S().resume_rendering = true;
}

void Scheduler::ExecutePreRecordedSecondary(const RenderState& state, vk::CommandBuffer secondary,
                                            bool resume_pass) {
    const std::array<vk::CommandBuffer, 1> arr{secondary};
    ExecutePreRecordedSecondaries(state, arr, resume_pass);
}

void Scheduler::ExecutePreRecordedSecondaries(const RenderState& state,
                                              std::span<const vk::CommandBuffer> secondaries,
                                              bool resume_pass) {
    if (secondaries.empty()) {
        return;
    }
    ASSERT(!S().is_rendering && !S().secondary);
    if (resume_pass) {
        S().render_state = OpenState(state);
        S().resume_rendering = true;
    } else {
        S().resume_rendering = false;
    }
    SetNextPassSecondaryContents(true);
    BeginRendering(state);
    if (secondaries.size() == 1) {
        const vk::CommandBuffer single = secondaries[0];
        Record([single](vk::CommandBuffer cmdbuf) { cmdbuf.executeCommands(single); });
    } else if (!IsRecordingDeferred()) {
        Record([secondaries](vk::CommandBuffer cmdbuf) {
            cmdbuf.executeCommands(
                vk::ArrayProxy<const vk::CommandBuffer>{static_cast<u32>(secondaries.size()),
                                                        secondaries.data()});
        });
    } else {
        std::vector<vk::CommandBuffer> vec(secondaries.begin(), secondaries.end());
        Record([vec = std::move(vec)](vk::CommandBuffer cmdbuf) {
            cmdbuf.executeCommands(vec);
        });
    }
    EndRendering();
    // The secondaries left their own dynamic state on the command buffer: the next inline draw
    // must re-emit it (and the descriptor sets a skipped write would otherwise leave stale).
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    V2SetSkip::Invalidate();
    S().resume_rendering = true;
}

void Scheduler::ExecutePreRecordedInOpenPass(std::span<const vk::CommandBuffer> secondaries) {
    ASSERT(S().is_rendering && S().pass_secondary_contents && !S().secondary);
    if (secondaries.empty()) {
        return;
    }
    if (secondaries.size() == 1) {
        const vk::CommandBuffer single = secondaries[0];
        Record([single](vk::CommandBuffer cmdbuf) { cmdbuf.executeCommands(single); });
    } else if (!IsRecordingDeferred()) {
        Record([secondaries](vk::CommandBuffer cmdbuf) {
            cmdbuf.executeCommands(
                vk::ArrayProxy<const vk::CommandBuffer>{static_cast<u32>(secondaries.size()),
                                                        secondaries.data()});
        });
    } else {
        std::vector<vk::CommandBuffer> vec(secondaries.begin(), secondaries.end());
        Record([vec = std::move(vec)](vk::CommandBuffer cmdbuf) {
            cmdbuf.executeCommands(vec);
        });
    }
    // The secondaries left their own dynamic state (and descriptor memo) on the command buffer.
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    V2SetSkip::Invalidate();
}

void Scheduler::ExecutePreRecordedSecondariesKeepOpen(const RenderState& state,
                                                      std::span<const vk::CommandBuffer> secondaries,
                                                      bool resume_pass) {
    if (secondaries.empty()) {
        return;
    }
    if (S().is_rendering && SameOpenState(S().render_state, state) &&
        S().pass_secondary_contents && !S().secondary) {
        ExecutePreRecordedInOpenPass(secondaries);
        return;
    }
    ASSERT(!S().is_rendering && !S().secondary);
    if (resume_pass) {
        S().render_state = OpenState(state);
        S().resume_rendering = true;
    } else {
        S().resume_rendering = false;
    }
    SetNextPassSecondaryContents(true);
    BeginRendering(state);
    if (secondaries.size() == 1) {
        const vk::CommandBuffer single = secondaries[0];
        Record([single](vk::CommandBuffer cmdbuf) { cmdbuf.executeCommands(single); });
    } else if (!IsRecordingDeferred()) {
        Record([secondaries](vk::CommandBuffer cmdbuf) {
            cmdbuf.executeCommands(
                vk::ArrayProxy<const vk::CommandBuffer>{static_cast<u32>(secondaries.size()),
                                                        secondaries.data()});
        });
    } else {
        std::vector<vk::CommandBuffer> vec(secondaries.begin(), secondaries.end());
        Record([vec = std::move(vec)](vk::CommandBuffer cmdbuf) {
            cmdbuf.executeCommands(vec);
        });
    }
    // Leave the pass open: the next pre-dispatched span of this state appends its commands
    // here until an inline draw or a transfer needs the instance.
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    V2SetSkip::Invalidate();
}

void Scheduler::EndRendering() {
    if (!S().is_rendering) {
        return;
    }
    if (S().secondary) [[unlikely]] {
        // The pass belongs to the primary: ending it from inside the secondary would record an
        // endRendering into a pass that continues. Abandon the capture; the tracker keeps the
        // primary's pass open.
        VkGameSecondaries::NoteAbort(VkGameSecondaries::AbortReason::PassEnd);
        S().secondary_abort = true;
        return;
    }
    if (S().prelude_capture) [[unlikely]] {
        // A command moved before the pass must not end it: its endRendering would land in the
        // prelude. Reported; the capture stops (what it already took stays before the pass).
        static std::atomic<u32> told{0};
        if (told.fetch_add(1) < 4) {
            std::printf("Pass prelude: EndRendering while capturing (%p)\n", __builtin_return_address(0));
        }
        S().prelude_capture = false;
    }
    S().prelude.reset();
    direct_prelude_open = false;
    S().pass_secondary_contents = false;
    S().pass_inline_contents = false;
    render_pass_serial.fetch_add(1, std::memory_order_relaxed);
    static const bool trace = bb_env_on("BB_PASS_BREAK_TRACE");
    if (trace) {
        S().pass_end_caller = __builtin_return_address(0);
    }
    CarrySuspend(true);
    S().is_rendering = false;
    if (pass_end_observer != nullptr) {
        pass_end_observer(__builtin_return_address(0));
    }
    const u32 crumb_id = S().pass_crumb_id;
    S().pass_crumb_id = 0;
    const u32 stream = crumb_stream;
    Record([stream, crumb_id](vk::CommandBuffer cmdbuf) {
        cmdbuf.endRendering();
        if (crumb_id) {
            Breadcrumbs::Mark(cmdbuf, stream, crumb_id, true);
        }
    });
    CarryResume(false);
    InvalidatePassDedup();
}

void Scheduler::TracePassBreak(void* caller, u64 bytes) {
    static std::mutex mutex;
    static std::unordered_map<void*, u64> callers;
    static std::unordered_map<void*, u64> caller_bytes;
    static u64 breaks = 0;
    static auto last = std::chrono::steady_clock::now();
    std::scoped_lock lk{mutex};
    ++callers[caller];
    caller_bytes[caller] += bytes;
    ++breaks;
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(5)) {
        return;
    }
    std::vector<std::pair<u64, void*>> top;
    for (const auto& [address, count] : callers) {
        top.emplace_back(count, address);
    }
    std::ranges::sort(top, std::greater{});
    std::printf("Render pass breaks (the same pass begun again): %llu in %.0f s\n",
                static_cast<unsigned long long>(breaks),
                std::chrono::duration<double>(now - last).count());
    for (size_t i = 0; i < std::min<size_t>(top.size(), 10); ++i) {
        Dl_info info{};
        dladdr(top[i].second, &info);
        std::printf("Render pass break caller: %llu x (~%.0f MB stored+loaded) %s+0x%lx\n",
                    static_cast<unsigned long long>(top[i].first),
                    double(caller_bytes[top[i].second]) / 1e6,
                    info.dli_fname ? info.dli_fname : "?",
                    static_cast<unsigned long>(reinterpret_cast<uintptr_t>(top[i].second) -
                                               reinterpret_cast<uintptr_t>(info.dli_fbase)));
    }
    callers.clear();
    caller_bytes.clear();
    breaks = 0;
    last = now;
}

void Scheduler::TraceDirectRecording(void* caller) {
    static const bool enabled = bb_env_on("BB_RECORDER_TRACE");
    if (!enabled) {
        return;
    }
    static std::mutex mutex;
    static std::unordered_map<void*, u64> callers;
    static u64 calls;
    std::scoped_lock lk{mutex};
    ++callers[caller];
    if (++calls % 2000) {
        return;
    }
    std::vector<std::pair<u64, void*>> top;
    for (const auto& [address, count] : callers) {
        top.emplace_back(count, address);
    }
    std::ranges::sort(top, std::greater{});
    for (size_t i = 0; i < std::min<size_t>(top.size(), 8); ++i) {
        Dl_info info{};
        dladdr(top[i].second, &info);
        std::printf("Recorder sync caller: %llu x %s+0x%lx\n",
                    static_cast<unsigned long long>(top[i].first),
                    info.dli_fname ? info.dli_fname : "?",
                    static_cast<unsigned long>(reinterpret_cast<uintptr_t>(top[i].second) -
                                               reinterpret_cast<uintptr_t>(info.dli_fbase)));
    }
    callers.clear();
}

std::unique_ptr<RecordChunk> Scheduler::AcquireChunk() {
    std::scoped_lock lk{recorder_mutex};
    if (free_chunks.empty()) {
        return std::make_unique<RecordChunk>();
    }
    auto chunk = std::move(free_chunks.back());
    free_chunks.pop_back();
    return chunk;
}

namespace {
constexpr u32 HostCopyGranuleShift = 16;
constexpr u64 HostCopyMaxGranules = 64; // larger notes and checks are treated as everywhere
u32 HostCopySlotOf(u64 granule, u32 slots) {
    return u32((granule * 0x9e3779b97f4a7c15ull) >> 40) % slots;
}
} // namespace

void Scheduler::NoteHostCopySource(u64 address, u64 size) {
    if (size == 0) {
        return;
    }
    const u64 first = address >> HostCopyGranuleShift;
    const u64 last = (address + size - 1) >> HostCopyGranuleShift;
    std::scoped_lock lk{host_copy_sources_mutex};
    const u64 seq = ++host_copy_source_seq;
    if (last - first >= HostCopyMaxGranules) {
        host_copy_big_seq = seq;
        return;
    }
    for (u64 g = first; g <= last; ++g) {
        auto& slot = host_copy_slots[HostCopySlotOf(g, HostCopySlots)];
        if (slot.seq > host_copy_sources_done && slot.granule != g) {
            slot.granule = HostCopyWildcard; // two pending granules share it
        } else if (slot.granule != HostCopyWildcard || slot.seq <= host_copy_sources_done) {
            slot.granule = g;
        }
        slot.seq = seq;
    }
}

void Scheduler::WaitHostCopiesFor(u64 address, u64 size) {
    {
        std::scoped_lock lk{host_copy_sources_mutex};
        bool overlap = host_copy_big_seq > host_copy_sources_done;
        const u64 first = address >> HostCopyGranuleShift;
        const u64 last = (address + std::max<u64>(size, 1) - 1) >> HostCopyGranuleShift;
        if (last - first >= HostCopyMaxGranules) {
            overlap = true;
        }
        for (u64 g = first; !overlap && g <= last; ++g) {
            const auto& slot = host_copy_slots[HostCopySlotOf(g, HostCopySlots)];
            overlap = slot.seq > host_copy_sources_done &&
                      (slot.granule == g || slot.granule == HostCopyWildcard);
        }
        if (!overlap) {
            BbStats::host_copy_waits_skipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    WaitHostCopies();
}

void Scheduler::WaitHostCopies() {
    u64 sources_seen;
    {
        std::scoped_lock lk{host_copy_sources_mutex};
        sources_seen = host_copy_source_seq;
    }
    // Copies noted after this point may still run when the waits below return.
    struct Forget {
        Scheduler& s;
        u64 seen;
        ~Forget() {
            std::scoped_lock lk{s.host_copy_sources_mutex};
            s.host_copy_sources_done = std::max(s.host_copy_sources_done, seen);
        }
    } forget{*this, sources_seen};
    const u64 copies = host_copies_issued.load(std::memory_order_acquire);
    if (host_copies_done.load(std::memory_order_acquire) < copies) {
        BbStats::WaitTimer timer{BbStats::host_copies_wait_ns};
        BbStats::host_copy_waits.fetch_add(1, std::memory_order_relaxed);
        KickRecording(true);
        while (host_copies_done.load(std::memory_order_acquire) < copies) {
            std::this_thread::yield();
        }
    }
    BbStats::WaitTimer timer{BbStats::copy_threads_wait_ns};
    BbCopy::WaitAsync();
}

void Scheduler::WaitSubmitted(u64 tick) {
    u64 submitted = submitted_tick.load(std::memory_order_acquire);
    if (submitted >= tick) {
        return;
    }
    static const bool watchdog = bb_env_on("BB_TICK_WAIT_WATCHDOG") != 0;
    ActiveSubmitWaitScope active_waiter{*this};
    if (direct_submit_mode && direct_submit_pool) {
        direct_submit_pool->WakeConsumer();
    }
    if (!watchdog) {
        while (submitted < tick) {
            submitted_tick.wait(submitted, std::memory_order_acquire);
            submitted = submitted_tick.load(std::memory_order_acquire);
        }
        return;
    }
    // BB_TICK_WAIT_WATCHDOG: the wait has no timeout (a timeout would let the caller's work
    // overtake the queued submission); print what the ticks are instead, so a wait that never
    // ends (an inverted or a lost submission) names itself.
    std::unique_lock lk{submitted_cv_mutex};
    SubmittedCvWaitScope waiter{*this};
    const auto start = std::chrono::steady_clock::now();
    auto next_report = start + std::chrono::seconds(5);
    while ((submitted = submitted_tick.load(std::memory_order_seq_cst)) < tick) {
        submitted_cv.wait_for(lk, std::chrono::seconds(1));
        const auto now = std::chrono::steady_clock::now();
        if (now < next_report) {
            continue;
        }
        next_report = now + std::chrono::seconds(5);
        work_semaphore.Refresh();
        std::printf("GPU tick wait: submission %llu not handed to the queue after %lld s "
                    "(recording %llu, handed to the queue %llu, GPU finished %llu)\n",
                    (unsigned long long)tick,
                    (long long)std::chrono::duration_cast<std::chrono::seconds>(now - start).count(),
                    (unsigned long long)CurrentTick(), (unsigned long long)submitted,
                    (unsigned long long)work_semaphore.KnownGpuTick());
        std::fflush(stdout);
    }
}

void Scheduler::KickRecording(bool force) {
    ProducerScope producer{*this, "KickRecording"};
    if (S().secondary) [[unlikely]] {
        return; // every command is already in the secondary buffer
    }
    if (workers.empty()) {
        return;
    }
    // BB_PASS_PRELUDE: the chunks holding an open pass's prelude wait until the pass ends.
    if (!force && S().prelude) {
        return;
    }
    // The direct segment and its flag belong to the sequencer: a pass stream's Record() and
    // KickRecording() (the end of its draw) must not end that command buffer or clear the flag
    // from another thread. The lane flag too, not only tls_stream: a submission seals the stream
    // first.
    if (tls_stream == nullptr && !tls_pass_worker) {
        // Callers kick where nobody holds the raw command buffer: deferral resumes.
        if (direct_segment) {
            LeaveDirectSegment();
        }
        direct_mode = false;
        if (!force) {
            MaybeSplit();
        }
    }
    // Batches of tens of KiB keep the queue handoff cheap relative to the work it carries.
    // BB_KICK_BYTES: a sleeping recorder is woken per batch, a futex call each. Default 128 KiB on
    // integrated GPUs (Steam Deck inFAMOUS: 8.85 -> 9.1 FPS), 32 KiB on discrete ones (PC: 128 KiB
    // was 2 % slower: the GPU waits for the first batch).
    static const u64 kick_bytes = u64(std::max<long long>(
        bb_env_int("BB_KICK_BYTES", instance.IsIntegrated() ? 128 * 1024 : 32 * 1024), 4096));
    if (!force && S().full_chunks.empty() && CurrentChunk().Size() < kick_bytes) {
        return;
    }
    HandOver();
}

void Scheduler::MaybeSplit() {
    // A pass worker's stream is one segment: it is never cut (SealStream ends it).
    if (tls_stream != nullptr || workers.size() < 2 || current_segment + 1 >= MaxSegments || !IsRecordingDeferred() ||
        BbToggle::Disabled(BbToggle::ParallelRecording)) {
        return;
    }
    // Cutting inside a render pass closes and reopens it: only after a longer stretch.
    const size_t bytes = S().segment_bytes + CurrentChunk().Size();
    if (bytes < (S().is_rendering ? 2 * split_bytes : split_bytes)) {
        return;
    }
    // BB_PASS_MT: never inside a pass; CutSegment() cuts at the next pass boundary instead.
    if (S().is_rendering && PassMt::Enabled()) {
        S().pass_split_pending = true;
        return;
    }
    S().pass_split_pending = false; // this cut happens here instead
    if (S().is_rendering) {
        CarrySuspend(true);
        Record([](vk::CommandBuffer cmdbuf) { cmdbuf.endRendering(); });
        S().is_rendering = false;
        S().resume_rendering = true;
    } else {
        CarrySuspend(false);
    }
    if (async_submit) {
        // Its recording thread ends the segment's command buffer (the pool is that thread's).
        Record([stream = crumb_stream, end_id = NoteStreamEndId()](vk::CommandBuffer cmdbuf) { MarkCommandStreamEnd(cmdbuf, stream, end_id); Check(cmdbuf.end()); });
    }
    HandOver();
    ++current_segment;
    batch->segments[current_segment] = vk::CommandBuffer{};
    S().segment_bytes = 0;
    active_worker.store(current_segment % workers.size(), std::memory_order_relaxed);
    // The next command buffer starts without dynamic state: the next draw sets all of it.
    // Everything else (pipeline, vertex and index buffers, descriptors, push constants) every
    // draw and dispatch records itself.
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    CarryResume(false);
}

void Scheduler::CutSegment() {
    // BB_PASS_MT: the cut that MaybeSplit would have made inside the pass, made here instead:
    // the pass is closed, so its command buffer is ended and handed over whole.
    if (tls_stream != nullptr || workers.size() < 2 || current_segment + 1 >= MaxSegments || !IsRecordingDeferred() ||
        BbToggle::Disabled(BbToggle::ParallelRecording)) {
        return;
    }
    const size_t bytes = S().segment_bytes + CurrentChunk().Size();
    CarrySuspend(false);
    if (async_submit) {
        // Its recording thread ends the segment's command buffer (the pool is that thread's).
        Record([stream = crumb_stream, end_id = NoteStreamEndId()](vk::CommandBuffer cmdbuf) { MarkCommandStreamEnd(cmdbuf, stream, end_id); Check(cmdbuf.end()); });
    }
    HandOver();
    ++current_segment;
    batch->segments[current_segment] = vk::CommandBuffer{};
    S().segment_bytes = 0;
    active_worker.store(current_segment % workers.size(), std::memory_order_relaxed);
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    CarryResume(false);
    PassMt::NoteCut(bytes);
}

void Scheduler::CutPendingSegmentBeforePass() {
    if (!S().pass_split_pending) {
        return;
    }
    S().pass_split_pending = false;
    CutSegment();
}

bool Scheduler::ReservePassSegment(RecordStream& stream, RecordStream* prologue) {
    // Room for the reserved segments and the main stream's next one.
    if (tls_stream != nullptr || workers.size() < 2 || !async_submit || direct_mode ||
        current_segment + 4 >= MaxSegments || !IsRecordingDeferred() ||
        BbToggle::Disabled(BbToggle::ParallelRecording)) {
        return false;
    }
    // The main stream's segment ends as at a pass cut: its render pass and command buffer close.
    if (S().is_rendering) {
        EndRendering();
    }
    CarrySuspend(false);
    Record([stream = crumb_stream, end_id = NoteStreamEndId()](vk::CommandBuffer cmdbuf) { MarkCommandStreamEnd(cmdbuf, stream, end_id); Check(cmdbuf.end()); });
    HandOver();
    const auto reserve = [this](RecordStream& reserved) {
        ++current_segment;
        batch->segments[current_segment] = vk::CommandBuffer{};
        {
            std::scoped_lock lk{recorder_mutex};
            batch->open[current_segment] = 1;
        }
        open_streams.fetch_add(1, std::memory_order_acq_rel);
        reserved.segment = current_segment;
        reserved.batch = batch;
        reserved.is_rendering = false;
        reserved.resume_rendering = false;
        reserved.pass_split_pending = false;
        reserved.pass_secondary_contents = false;
        reserved.pass_inline_contents = false;
        reserved.render_state = {};
        reserved.segment_bytes = 0;
        reserved.dynamic_state.Invalidate();
        ++reserved.command_buffer_epoch;
        ++reserved.pass_epoch;
    };
    if (prologue != nullptr) {
        reserve(*prologue);
    }
    reserve(stream);
    // The main stream goes on after the reserved segment.
    ++current_segment;
    batch->segments[current_segment] = vk::CommandBuffer{};
    S().segment_bytes = 0;
    S().pass_split_pending = false;
    active_worker.store(current_segment % workers.size(), std::memory_order_relaxed);
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    CarryResume(false);
    // What follows the reserved segment may have been recorded before it (the pass worker is
    // behind): a barrier between them.
    Record([](vk::CommandBuffer cmdbuf) {
        const vk::MemoryBarrier2 barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
        };
        cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
    });
    return true;
}

void Scheduler::EnterStream(RecordStream& stream) {
    if (!stream.record_chunk) {
        stream.record_chunk = AcquireChunk();
    }
    tls_stream = &stream;
}

void Scheduler::SealStream() {
    RecordStream& stream = *tls_stream;
    if (stream.is_rendering) {
        EndRendering();
    }
    // Its recording thread ends the segment's command buffer (the pool is that thread's).
    Record([stream = crumb_stream, end_id = NoteStreamEndId()](vk::CommandBuffer cmdbuf) { MarkCommandStreamEnd(cmdbuf, stream, end_id); Check(cmdbuf.end()); });
    HandOver();
    {
        std::scoped_lock lk{recorder_mutex};
        stream.batch->open[stream.segment] = 0;
    }
    open_streams.fetch_sub(1, std::memory_order_acq_rel);
    tls_stream = nullptr;
    // Ordered tasks after the segment (a submission) may be ready now.
    for (auto& worker : workers) {
        worker->cv.notify_one();
    }
    recorder_idle_cv.notify_all();
}

void Scheduler::HandOver() {
    if (S().secondary) [[unlikely]] {
        VkGameSecondaries::NoteAbort(VkGameSecondaries::AbortReason::SegmentCut);
        S().secondary_abort = true; // a segment cut cannot happen inside a secondary
        return;
    }
    // Entered from inside Record*() on this thread: a fault handler recording mid-command.
    if (const char* inside = producer_scope_where;
        inside && (std::strcmp(inside, "Record") == 0 || std::strcmp(inside, "RecordData") == 0 ||
                   std::strcmp(inside, "RecordOrdered") == 0 ||
                   std::strcmp(inside, "RetireChunk") == 0)) {
        ReportProducer("REENTERED recording", u32(gettid()), inside, "HandOver");
    }
    ProducerScope producer{*this, "HandOver"};
    // BB_PASS_PRELUDE: the open pass's prelude goes with its chunk; nothing more is added to it.
    S().prelude.reset();
    if (!S().record_chunk || !S().ordered_chunk) {
        // Left behind by another HandOver interrupted between handing a chunk over and
        // taking a new one (see ProducerScope). Recover instead of dereferencing null.
        ReportProducer("HandOver without a current chunk", producer_tid.load(), "?", "HandOver");
        if (!S().record_chunk) {
            S().record_chunk = AcquireChunk();
        }
        if (!S().ordered_chunk) {
            S().ordered_chunk = AcquireChunk();
        }
    }
    const bool commands = !S().full_chunks.empty() || !S().record_chunk->Empty();
    // A pass worker's stream hands over commands only; ordered tasks stay on the main stream.
    const bool ordered =
        !S().ordered_full.empty() || !S().ordered_chunk->Empty();
    if (!commands && !ordered) {
        return;
    }
    if (commands) {
        BumpChunkEpoch();
    }
    // The chunks that take the current ones' places, taken first (AcquireChunk locks
    // recorder_mutex) and swapped in below: record_chunk and ordered_chunk are never null, not
    // even for a fault handler recording on this thread meanwhile (issue #100).
    std::unique_ptr<RecordChunk> next_record = S().record_chunk->Empty() ? nullptr : AcquireChunk();
    std::unique_ptr<RecordChunk> next_ordered = !ordered || S().ordered_chunk->Empty() ? nullptr : AcquireChunk();
    if (!instance.IsIntegrated()) {
        VideoCore::DrainHostWriteCombine();
    }
    const u32 segment = HandSegment();
    SubmissionBatch* const hand_batch = HandBatch();
    Worker& worker = *workers[segment % workers.size()];
    bool wake = false;
    {
        std::scoped_lock lk{recorder_mutex};
        if (commands) {
            for (auto& chunk : S().full_chunks) {
                chunk->segment = segment;
                chunk->batch = hand_batch;
                worker.queue.push_back(std::move(chunk));
                ++hand_batch->handed[segment];
            }
            if (next_record) {
                S().record_chunk.swap(next_record); // next_record: the chunk handed over
                S().segment_bytes += next_record->Size();
                next_record->segment = segment;
                next_record->batch = hand_batch;
                worker.queue.push_back(std::move(next_record));
                ++hand_batch->handed[segment];
            }
            worker.queued.store(worker.queue.size(), std::memory_order_release);
            wake = worker.sleeping;
        }
        if (ordered) {
            // They run after the commands handed over with them (recorded before or among them).
            const auto queue = [&](std::unique_ptr<RecordChunk> chunk) {
                chunk->segment = segment;
                chunk->batch = hand_batch;
                chunk->after = hand_batch->handed[segment];
                ordered_queue.push_back(std::move(chunk));
            };
            for (auto& chunk : S().ordered_full) {
                queue(std::move(chunk));
            }
            if (next_ordered) {
                S().ordered_chunk.swap(next_ordered); // next_ordered: the chunk handed over
                queue(std::move(next_ordered));
            }
            ordered_queued.store(ordered_queue.size(), std::memory_order_release);
            // Any thread may run them; the current segment's thread is woken for them (when it
            // sleeps): it spins for work anyway, and waking another thread per small copy cost
            // a few percent of the frame rate on 4 cores / 8 threads. A thread that is awake
            // picks them up by itself.
            if (!ordered_running) {
                wake |= worker.sleeping;
            }
        }
    }
    S().full_chunks.clear();
    S().ordered_full.clear();
    // A busy thread picks the new chunks up by itself: waking it is a syscall per draw.
    if (wake) {
        worker.cv.notify_one();
    }
}

bool Scheduler::RecordingIdle() const {
    if (!ordered_queue.empty() || ordered_running ||
        open_streams.load(std::memory_order_acquire) != 0) {
        return false;
    }
    for (const auto& worker : workers) {
        if (!worker->queue.empty() || worker->busy) {
            return false;
        }
    }
    return true;
}

std::deque<std::unique_ptr<RecordChunk>>::const_iterator Scheduler::NextOrdered() const {
    // Oldest first by the stream's order (submission, segment, position in it), not by when it
    // was handed over: a pass worker hands its tasks over while later segments' are queued.
    auto best = ordered_queue.begin();
    for (auto it = ordered_queue.begin(); it != ordered_queue.end(); ++it) {
        const RecordChunk& a = **it;
        const RecordChunk& b = **best;
        if (std::tuple{a.batch->seq, a.segment, a.after} < std::tuple{b.batch->seq, b.segment, b.after}) {
            best = it;
        }
    }
    return best;
}

bool Scheduler::OrderedReady() const {
    if (ordered_queue.empty() || ordered_running) {
        return false;
    }
    const RecordChunk& next = **NextOrdered();
    for (u32 i = 0; i < next.segment; ++i) {
        // A segment a pass worker has not sealed may still grow.
        if (next.batch->open[i] != 0 || next.batch->recorded[i] != next.batch->handed[i]) {
            return false;
        }
    }
    return next.batch->recorded[next.segment] >= next.after;
}

void Scheduler::SyncRecording() {
    if (S().secondary) [[unlikely]] {
        VkGameSecondaries::NoteAbort(VkGameSecondaries::AbortReason::Sync);
        S().secondary_abort = true;
        return;
    }
    if (workers.empty()) {
        return;
    }
    if (tls_stream != nullptr) {
        SealStream(); // waiting for the recording threads includes this stream's segment
    }
    KickRecording(true);
    BbStats::WaitTimer timer{BbStats::sync_recording_ns};
    std::unique_lock lk{recorder_mutex};
    recorder_idle_cv.wait(lk, [this] { return RecordingIdle(); });
}

bool Scheduler::EnterDirectMode() {
    if (direct_submit_mode || workers.empty()) {
        if (direct_submit_mode && !current_cmdbuf) [[unlikely]] {
            EnsureDirectMainOpen();
        }
        return false;
    }
    if (S().secondary) [[unlikely]] {
        VkGameSecondaries::NoteAbort(VkGameSecondaries::AbortReason::Direct);
        S().secondary_abort = true;
        return false;
    }
    if (tls_stream != nullptr) {
        SealStream(); // a pass worker's segment ends before the direct commands
    }
    InvalidateCommandDedup();
    // With submissions going out from the recording threads, the commands recorded
    // here get a segment of their own, from this thread's pool, after the segments handed over:
    // the recording threads go on with those instead of this thread waiting for them (~90 us,
    // the upscaler's passes every frame). BB_DIRECT_SEGMENT=0: the wait.
    static const bool own_segment = !bb_env_off("BB_DIRECT_SEGMENT");
    if (own_segment && async_submit && current_segment + 2 < MaxSegments &&
        !BbToggle::Disabled(BbToggle::ThreadedRecording)) {
        if (S().is_rendering) {
            CarrySuspend(true);
            Record([](vk::CommandBuffer cmdbuf) { cmdbuf.endRendering(); });
            S().is_rendering = false;
            S().resume_rendering = true;
        } else {
            CarrySuspend(false);
        }
        // A segment nothing was handed to yet is not begun: it becomes the direct one.
        const bool untouched =
            batch->handed[current_segment] == 0 && S().full_chunks.empty() && CurrentChunk().Empty();
        if (!untouched) {
            // Its recording thread ends the segment's command buffer (the pool is that thread's).
            Record([stream = crumb_stream, end_id = NoteStreamEndId()](vk::CommandBuffer cmdbuf) { MarkCommandStreamEnd(cmdbuf, stream, end_id); Check(cmdbuf.end()); });
            HandOver();
            ++current_segment;
            S().pass_split_pending = false; // the segment ended here (BB_PASS_MT)
        }
        if (!direct_pool) {
            direct_pool = std::make_unique<CommandPool>(instance, &work_semaphore);
        }
        current_cmdbuf = BeginCommandBuffer(*direct_pool);
        batch->segments[current_segment] = current_cmdbuf;
        S().segment_bytes = 0;
        direct_mode = true;
        direct_segment = true;
        S().dynamic_state.Invalidate();
        CarryResume(false);
        return false;
    }
    SyncRecording();
    direct_mode = true;
    // The recording threads are idle: this thread may use the segment's command pool.
    auto& cmdbuf = batch->segments[current_segment];
    if (!cmdbuf) {
        cmdbuf = BeginCommandBuffer(*workers[current_segment % workers.size()]->pool);
    }
    current_cmdbuf = cmdbuf;
    return true;
}

void Scheduler::LeaveDirectSegment() {
    if (S().is_rendering) {
        CarrySuspend(true);
        current_cmdbuf.endRendering();
        S().is_rendering = false;
        S().resume_rendering = true;
    } else {
        CarrySuspend(false);
    }
    NoteStreamEnd(current_cmdbuf);
    Check(current_cmdbuf.end());
    current_cmdbuf = vk::CommandBuffer{};
    direct_mode = false;
    direct_segment = false;
    ++current_segment;
    S().pass_split_pending = false; // the direct segment ended the stream (BB_PASS_MT)
    batch->segments[current_segment] = vk::CommandBuffer{};
    S().segment_bytes = 0;
    active_worker.store(current_segment % workers.size(), std::memory_order_relaxed);
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    CarryResume(false);
}

void Scheduler::RecorderThread(std::stop_token stoken, u32 index) {
    BbThreads::gpu_side_helper = true; // the submissions go out from here (ordered tasks)
    if (index == 0) {
        Common::SetCurrentThreadName("bb:VkRecorder");
    } else {
        char name[16];
        std::snprintf(name, sizeof(name), "bb:VkRecorder%u", index);
        Common::SetCurrentThreadName(name);
    }
    BbThreads::MakeCritical();
    Worker& worker = *workers[index];
    std::vector<std::unique_ptr<RecordChunk>> ordered;
    const auto has_work = [&] {
        return !worker.queue.empty() || OrderedReady();
    };
    while (true) {
        // The thread of the segment being recorded spins briefly before sleeping: its next
        // chunk usually follows within microseconds, and a sleeping thread costs the producer
        // a wake-up syscall per kick. With few hardware threads (Steam Deck: 8) the spin would
        // take time from guest threads. The others sleep until a new segment reaches them.
        if (active_worker.load(std::memory_order_relaxed) == index) {
            static const auto spin_time = std::chrono::microseconds(
                (bb_cpu_deck_opt() && BbThreads::Available() <= 8) ? 0
                : BbThreads::Available() >= 12                     ? 200
                                                                   : 20);
            if (spin_time.count() > 0) {
                const auto spin_until = std::chrono::steady_clock::now() + spin_time;
                for (u32 spins = 1; worker.queued.load(std::memory_order_acquire) == 0 &&
                                    ordered_queued.load(std::memory_order_acquire) == 0;
                     ++spins) {
                    __builtin_ia32_pause();
                    // The clock is read every 256 pauses, not per iteration.
                    if (!(spins & 255) &&
                        (stoken.stop_requested() || std::chrono::steady_clock::now() >= spin_until)) {
                        break;
                    }
                }
            }
        }
        std::unique_ptr<RecordChunk> chunk;
        {
            std::unique_lock lk{recorder_mutex};
            if (!has_work()) {
                worker.sleeping = true;
                worker.cv.wait(lk, stoken, has_work);
                worker.sleeping = false;
                if (!has_work()) {
                    return; // stop requested
                }
            }
            if (OrderedReady()) {
                // Every chunk whose commands are recorded, in order.
                do {
                    const auto next = NextOrdered();
                    ordered.push_back(std::move(const_cast<std::unique_ptr<RecordChunk>&>(*next)));
                    ordered_queue.erase(next);
                } while (OrderedReady());
                ordered_running = true;
                ordered_queued.store(ordered_queue.size(), std::memory_order_release);
            } else {
                chunk = std::move(worker.queue.front());
                worker.queue.pop_front();
                worker.queued.store(worker.queue.size(), std::memory_order_release);
                worker.busy = true;
            }
        }
        if (!ordered.empty()) {
            for (auto& task : ordered) {
                task->Execute({});
            }
            std::scoped_lock lk{recorder_mutex};
            for (auto& task : ordered) {
                free_chunks.push_back(std::move(task));
            }
            ordered.clear();
            ordered_running = false;
            recorder_idle_cv.notify_all();
            continue;
        }
        // The segment's command buffer is begun by the first chunk; it is ended at the
        // submission, after SyncRecording(). Only this thread uses the pool meanwhile.
        auto& cmdbuf = chunk->batch->segments[chunk->segment];
        if (!cmdbuf) {
            cmdbuf = BeginCommandBuffer(*worker.pool);
        }
        chunk->Execute(cmdbuf);
        {
            std::scoped_lock lk{recorder_mutex};
            ++chunk->batch->recorded[chunk->segment];
            free_chunks.push_back(std::move(chunk));
            worker.busy = false;
            if (worker.queue.empty()) {
                recorder_idle_cv.notify_all();
            }
        }
    }
}

void Scheduler::DeferToSubmission(Common::UniqueFunction<void, u64>&& bine_func) {
    // The commands recorded before the caller's call belong to the current batch or an earlier
    // one. Reading the batch after recording means the callback can only be run later than the
    // commands' submission, never earlier (see the declaration).
    const u64 seq = current_batch_seq.load(std::memory_order_acquire);
    std::scoped_lock lk{submit_defer_mutex};
    submit_deferred.push_back({seq, std::move(bine_func)});
    num_submit_deferred.fetch_add(1u, std::memory_order_release);
}

void Scheduler::RunSubmissionDeferred(u64 bine_batch_seq, u64 bine_tick) {
    if (num_submit_deferred.load(std::memory_order_acquire) == 0u) {
        return;
    }
    std::vector<Common::UniqueFunction<void, u64>> ready;
    {
        std::scoped_lock lk{submit_defer_mutex};
        std::size_t keep = 0;
        for (std::size_t i = 0; i < submit_deferred.size(); ++i) {
            DeferredSubmission& entry = submit_deferred[i];
            if (entry.batch_seq > bine_batch_seq) {
                submit_deferred[keep++] = std::move(entry);
            } else {
                ready.push_back(std::move(entry.func));
            }
        }
        const u32 removed = static_cast<u32>(submit_deferred.size() - keep);
        submit_deferred.resize(keep);
        if (removed != 0u) {
            num_submit_deferred.fetch_sub(removed, std::memory_order_release);
        }
    }
    for (Common::UniqueFunction<void, u64>& func : ready) {
        u64 tick = bine_tick;
        func(std::move(tick));
    }
}

void Scheduler::RunSubmissionDeferredBatch(std::span<DirectSubmitBatch* const> bine_batches) {
    if (bine_batches.empty() || num_submit_deferred.load(std::memory_order_acquire) == 0u) {
        return;
    }
    const u64 max_batch_seq = bine_batches.back()->batch_seq;
    struct ReadyCallback {
        Common::UniqueFunction<void, u64> func;
        u64 tick;
    };
    std::vector<ReadyCallback> ready;
    {
        std::scoped_lock lk{submit_defer_mutex};
        std::size_t keep = 0;
        for (std::size_t i = 0; i < submit_deferred.size(); ++i) {
            DeferredSubmission& entry = submit_deferred[i];
            if (entry.batch_seq > max_batch_seq) {
                submit_deferred[keep++] = std::move(entry);
            } else {
                u64 assigned_tick = bine_batches.back()->timeline_tick;
                for (DirectSubmitBatch* const b : bine_batches) {
                    if (entry.batch_seq <= b->batch_seq) {
                        assigned_tick = b->timeline_tick;
                        break;
                    }
                }
                ready.push_back({std::move(entry.func), assigned_tick});
            }
        }
        const u32 removed = static_cast<u32>(submit_deferred.size() - keep);
        submit_deferred.resize(keep);
        if (removed != 0u) {
            num_submit_deferred.fetch_sub(removed, std::memory_order_release);
        }
    }
    for (ReadyCallback& item : ready) {
        u64 tick = item.tick;
        item.func(std::move(tick));
    }
}

u32 Scheduler::NoteStreamEndId() {
    if (!Breadcrumbs::InternalCrumbsEnabled()) {
        return 0;
    }
    return Breadcrumbs::Note(crumb_stream,
                             {.kind = Breadcrumbs::Kind::Internal, .name = "command stream end"});
}

void Scheduler::NoteStreamEnd(vk::CommandBuffer cmdbuf) {
    MarkCommandStreamEnd(cmdbuf, crumb_stream, NoteStreamEndId());
}

std::string Scheduler::DescribeOrdered() {
    const auto ms_since = [](u64 since) {
        if (since == 0) {
            return 0.0;
        }
        return double(NowNs() - since) / 1'000'000.0;
    };
    std::string out;
    const u32 stage = ordered_stage.load(std::memory_order_acquire);
    if (stage != 0) {
        static constexpr const char* names[] = {"none", "host copies (BbCopy::WaitAsync)",
                                                "submit_mutex", "vkQueueSubmit2 (bind sparse / submit)",
                                                "after-submit (timeline, deferred, free batch)"};
        const u32 tid = ordered_tid.load(std::memory_order_relaxed);
        out += fmt::format("  ordered submission: tick {} in \"{}\" for {:.1f} ms (thread {} {})\n",
                           ordered_tick.load(std::memory_order_relaxed), names[std::min(stage, 4u)],
                           ms_since(ordered_stage_since_ns.load(std::memory_order_relaxed)), tid,
                           ThreadName(tid));
    } else {
        out += "  ordered submission: none running\n";
    }
    if (direct_submit_mode && direct_submit_pool) {
        out += fmt::format(
            "  bb:VkSubmit: queued={}, pending={}, free={}, submitted={}, retired={}, last_retired_tick={}\n",
            direct_submit_pool->QueuedSubmitCount(), direct_submit_pool->PendingBatchCount(),
            direct_submit_pool->FreeBatchCount(), direct_submit_pool->SubmittedBatchCount(),
            direct_submit_pool->RetiredBatchCount(), direct_submit_pool->LastRetiredTick());
        return out;
    }
    std::unique_lock lk{recorder_mutex, std::try_to_lock};
    if (!lk.owns_lock()) {
        out += fmt::format("  ordered queue: recorder_mutex is held; {} chunk(s) queued\n",
                           ordered_queued.load(std::memory_order_acquire));
        return out;
    }
    out += fmt::format("  ordered queue: {} chunk(s), running={}, open streams {}, batches {}\n",
                       ordered_queue.size(), ordered_running,
                       open_streams.load(std::memory_order_acquire), next_batch_seq - 1);
    if (!ordered_queue.empty()) {
        const RecordChunk& head = **NextOrdered();
        const u32 recorded = head.batch->recorded[head.segment];
        const u32 handed = head.batch->handed[head.segment];
        out += fmt::format("    head: batch {} segment {} after {} (recorded {}/{}, open {}), "
                           "recording tick {} queued {:.1f} ms ago\n",
                           head.batch->seq, head.segment, head.after, recorded, handed,
                           u32(head.batch->open[head.segment]), head.diag_tick,
                           ms_since(head.diag_since_ns));
    }
    for (size_t i = 0; i < workers.size(); ++i) {
        const Worker& worker = *workers[i];
        out += fmt::format("    bb:VkRecorder{}: {} chunk(s) queued, busy={}, sleeping={}\n", i,
                           worker.queue.size(), worker.busy, worker.sleeping);
    }
    return out;
}

namespace {
void RecordSubmitCaller(const char* tag, const void* ra, u32 records) noexcept {
    static const bool enabled = bb_env_on("BB_SUBMIT_CALLER_STATS") != 0;
    if (!enabled) {
        return;
    }
    struct Entry {
        const char* tag = nullptr;
        const void* ra = nullptr;
        u64 count = 0;
        u64 empty = 0;
    };
    static std::mutex mutex;
    static std::array<Entry, 64> entries{};
    static u64 total = 0;
    std::scoped_lock lk{mutex};
    for (auto& e : entries) {
        if (e.ra == ra && e.tag == tag) {
            ++e.count;
            if (records == 0) {
                ++e.empty;
            }
            break;
        }
        if (e.ra == nullptr) {
            e.tag = tag;
            e.ra = ra;
            e.count = 1;
            e.empty = (records == 0) ? 1 : 0;
            break;
        }
    }
    if (++total % 300 == 0) {
        std::printf("Submit callers (last 300):\n");
        for (auto& e : entries) {
            if (e.count == 0) {
                continue;
            }
            Dl_info info{};
            dladdr(e.ra, &info);
            std::printf("  [%s] %llu (empty %llu) <- %s+%#tx (%p)\n", e.tag,
                        static_cast<unsigned long long>(e.count),
                        static_cast<unsigned long long>(e.empty),
                        info.dli_sname ? info.dli_sname : "?",
                        info.dli_saddr
                            ? (reinterpret_cast<const char*>(e.ra) -
                               reinterpret_cast<const char*>(info.dli_saddr))
                            : std::ptrdiff_t{0},
                        e.ra);
            e.count = 0;
            e.empty = 0;
        }
        std::fflush(stdout);
    }
}
} // namespace

u64 Scheduler::Flush(SubmitInfo& info) {
    const GameVkDirect::DirectProfScope bine_sched_flush_prof{
        GameVkDirect::DirectProf::SchedulerFlush};
    RecordSubmitCaller("Sched::Flush", __builtin_return_address(0), direct_records_in_batch);
    if (S().secondary) [[unlikely]] {
        // A submission cannot be recorded from inside the secondary: leave the capture first (the
        // caller's buffer is discarded by its owner) and let the submission be recorded on the
        // primary as usual.
        VkGameSecondaries::NoteAbort(VkGameSecondaries::AbortReason::Submission);
        S().secondary_abort = true;
        (void)EndSecondary(S().render_state);
    }
    return SubmitExecution(info);
}
void Scheduler::PaceSubmitDepth() {
    static const u64 depth = [] {
        const int value = bb_env_int("BB_V2_READY_SUBMIT_DEPTH", 0);
        return value > 0 ? u64(value) : 0;
    }();
    if (depth == 0) {
        return;
    }
    auto& semaphore = work_semaphore;
    semaphore.Refresh();
    const u64 newest = semaphore.CurrentTick() > 0 ? semaphore.CurrentTick() - 1 : 0;
    if (newest <= semaphore.KnownGpuTick() + depth) {
        return;
    }
    {
        BbWaitTrace::Scope trace;
        BbStats::WaitTimer timer{BbStats::tick_wait_ns};
        semaphore.Wait(newest - depth);
    }
}

u64 Scheduler::Flush() {
    SubmitInfo info{};
    return Flush(info);
}

u64 Scheduler::FlushLocked(SubmitInfo& info) {
    const GameVkDirect::DirectProfScope bine_sched_flush_prof{
        GameVkDirect::DirectProf::SchedulerFlush};
    if (S().secondary) [[unlikely]] {
        VkGameSecondaries::NoteAbort(VkGameSecondaries::AbortReason::Submission);
        S().secondary_abort = true;
        (void)EndSecondary(S().render_state);
    }
    ASSERT(!direct_submit_mode && !async_submit);
    PaceSubmitDepth();
    if (tls_stream != nullptr) {
        SealStream();
    }
    ProducerScope producer{*this, "FlushLocked"};
    if (PassMt::Enabled()) {
        PassMt::FinishSubmission();
    }
    return SubmitExecutionLocked(info);
}

void Scheduler::Finish() {
    const u64 tick = Flush();
    Wait(tick);
    if (direct_submit_mode && direct_submit_pool &&
        std::this_thread::get_id() != direct_submit_pool->WorkerThreadId()) {
        direct_submit_pool->Drain();
    }
}

void Scheduler::Wait(u64 tick) {
    if (tick == 0 || work_semaphore.IsFree(tick)) {
        return;
    }
    const GameVkDirect::DirectProfScope bine_wait_fence_prof{
        GameVkDirect::DirectProf::WaitFence};
    if (tick >= CurrentTick()) {
        Flush(); // the tick is the one being recorded: nothing would ever signal it
    }
    if (direct_submit_mode && direct_submit_pool &&
        std::this_thread::get_id() != direct_submit_pool->WorkerThreadId()) {
        if (!IsSubmitted(tick)) {
            direct_submit_pool->WakeConsumer();
            WaitSubmitted(tick);
        }
        if (work_semaphore.IsFree(tick)) {
            return;
        }
    }
    BbWaitTrace::Scope trace;
    BbStats::WaitTimer timer{BbStats::tick_wait_ns};
    work_semaphore.Wait(tick);
}

void Scheduler::FlushToTick(u64 target_tick) {
    if (target_tick == 0 || IsSubmitted(target_tick) || work_semaphore.IsFree(target_tick)) {
        return;
    }
    if (target_tick >= CurrentTick() && !S().secondary && !tls_pass_worker) {
        Flush();
    }
    if (direct_submit_mode && direct_submit_pool && !IsSubmitted(target_tick)) {
        direct_submit_pool->WakeConsumer();
    }
}

void Scheduler::WakeDirectSubmit() noexcept {
    if (direct_submit_mode && direct_submit_pool) {
        direct_submit_pool->WakeConsumer();
    }
}

u64 Scheduler::DirectPendingBatchCount() const noexcept {
    return (direct_submit_mode && direct_submit_pool) ? direct_submit_pool->PendingBatchCount() : 0ull;
}

void Scheduler::PopPendingOperations() {
    // A pass pool worker records packets while another worker holds Image&/Buffer& from the
    // caches: deferred operations (dead images, buffers) erase those entries, so they run on the
    // sequencer (stage B), as before the pool, whatever path of the packet asks. The flag, not
    // tls_stream: a submission from inside a pass seals the stream before it gets here.
    if (tls_pass_worker) {
        return;
    }
    // Every draw comes here: answer the empty queue before the secondary check, or a capture
    // with nothing deferred is refused on its first tail draw and the whole pass falls back
    // inline.
    if (num_pending_ops.load(std::memory_order_acquire) == 0) {
        return;
    }
    if (S().secondary) [[unlikely]] {
        // Deferred cleanup runs on the next draw outside the capture instead of aborting it.
        return;
    }
    std::scoped_lock lk{pending_ops_mutex};
    if (pending_ops.empty()) {
        return;
    }
    // Asking the driver is an ioctl: when the oldest operation is not free yet, only every
    // 32nd call asks (~0.3 ms apart at the draw rate).
    if (!work_semaphore.IsFree(pending_ops.front().gpu_tick)) {
        if ((++pending_polls & 31) != 0 && !BbToggle::Disabled(BbToggle::PendingPollLimit)) {
            return;
        }
        work_semaphore.Refresh();
    }
    while (!pending_ops.empty() && work_semaphore.IsFree(pending_ops.front().gpu_tick)) {
        auto op = std::move(pending_ops.front());
        pending_ops.pop_front();
        num_pending_ops.fetch_sub(1, std::memory_order_release);
        op.callback();
    }
}

SubmissionBatch* Scheduler::AcquireBatch() {
    std::scoped_lock lk{recorder_mutex};
    SubmissionBatch* next;
    if (free_batches.empty()) {
        next = all_batches.emplace_back(std::make_unique<SubmissionBatch>()).get();
    } else {
        next = free_batches.back();
        free_batches.pop_back();
    }
    next->Reset();
    next->seq = next_batch_seq++;
    current_batch_seq.store(next->seq, std::memory_order_release);
    return next;
}

void Scheduler::AllocateWorkerCommandBuffers() {
    if (async_submit) {
        // BB_ASYNC_SUBMIT: the earlier submissions may still be recorded (and their pools
        // used) on the recording threads: segment 0 is begun there too, on its first chunk,
        // or by EnterDirectMode once they are idle.
        batch = AcquireBatch();
        current_cmdbuf = vk::CommandBuffer{};
        direct_mode = false;
    } else {
        vk::CommandBufferBeginInfo cmd_begin{};
        cmd_begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
        current_cmdbuf = command_pool.Commit();
        Check(current_cmdbuf.begin(cmd_begin));
        if (DynCheck::Enabled()) {
            DynCheck::Begin(current_cmdbuf);
        }
        if (!batch) {
            batch = AcquireBatch();
        }
        batch->Reset();
        batch->segments[0] = current_cmdbuf;
    }
    current_segment = 0;
    S().segment_bytes = 0;
    S().pass_split_pending = false; // a new submission: the old segment ended with the previous one
    active_worker.store(0, std::memory_order_relaxed);

    // Invalidate dynamic state so it gets applied to the new command buffer.
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();

}

void Scheduler::QueueSubmit(std::span<const vk::CommandBuffer> cmdbufs, SubmitInfo& info) {
    // A prepared frame is first read by the present blit (Transfer), and diagnostic
    // dumps also read it before ColorAttachmentOutput. Waiting only at color output
    // lets those reads race the encode that produces the frame. All submission waits
    // cover their earliest consumers, regardless of their index in SubmitInfo.
    // vkQueueSubmit2: Mesa's anti-lag layer (AMD Anti-Lag 2) adds its timeline semaphore to the
    // signals; on vkQueueSubmit it shifts the submission's own signal values by one place (Mesa
    // 26.2: our timeline signalled with 0, the device lost at the title screen), on
    // vkQueueSubmit2 it is right.
    std::array<vk::SemaphoreSubmitInfo, SubmitInfo::MaxSemaphores> waits;
    const bool narrow_waits = GameVkDirect::VkNarrowBarriersEnabled();
    for (u32 i = 0; i < info.num_wait_semas; ++i) {
        waits[i] = {.semaphore = info.wait_semas[i],
                    .value = info.wait_ticks[i],
                    .stageMask = GameVkDirect::SelectSubmitWaitStageMask(
                        info.submit_kind == SubmitKind::Present, i, info.wait_ticks[i],
                        narrow_waits)};
    }
    std::array<vk::SemaphoreSubmitInfo, SubmitInfo::MaxSemaphores> signals;
    for (u32 i = 0; i < info.num_signal_semas; ++i) {
        signals[i] = {.semaphore = info.signal_semas[i],
                      .value = info.signal_ticks[i],
                      .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
    }
    thread_local std::vector<vk::CommandBufferSubmitInfo> buffers;
    buffers.clear();
    for (const vk::CommandBuffer cmdbuf : cmdbufs) {
        buffers.push_back({.commandBuffer = cmdbuf});
    }
    // Low latency: the frame this submission belongs to (Reflex: for the driver; Anti-Lag 2
    // times the submissions itself).
    auto& low_latency = LowLatency::Get();
    if (renders_frames && info.present_id == 0 && low_latency.Available()) {
        info.present_id = low_latency.RenderPresentId();
        low_latency.RenderSubmitStart();
    }
    const vk::LatencySubmissionPresentIdNV latency_id{.presentID = info.present_id};
    const vk::SubmitInfo2 submit{
        .pNext = info.present_id != 0 && low_latency.GetBackend() == LowLatency::Backend::Reflex
                     ? &latency_id
                     : nullptr,
        .waitSemaphoreInfoCount = info.num_wait_semas,
        .pWaitSemaphoreInfos = waits.data(),
        .commandBufferInfoCount = u32(buffers.size()),
        .pCommandBufferInfos = buffers.data(),
        .signalSemaphoreInfoCount = info.num_signal_semas,
        .pSignalSemaphoreInfos = signals.data(),
    };
    vk::Result result;
    {
        const GameVkDirect::DirectProfScope bine_queue_submit_prof{
            GameVkDirect::DirectProf::QueueSubmit};
        SubmitLock queue_lock{QueueMutex(), "scheduler.queue-submit"};
        for (auto& operation : info.before_submit) {
            operation();
        }
        if (SubmitSync::Enabled()) {
            SubmitSync::Record(instance.GetDevice(), instance.GetGraphicsQueue(), info.submit_kind,
                               {waits.data(), info.num_wait_semas},
                               {signals.data(), info.num_signal_semas});
        }
        BbStats::VkMemTimer timer{BbStats::t_vk_submit, BbStats::n_vk_submit};
        result = instance.GetGraphicsQueue().submit2(submit, info.fence);
    }
    if (result == vk::Result::eErrorDeviceLost) {
        Breadcrumbs::ReportDeviceLost("submit");
    }
    Check<"submit commands">(result);
    recorded_segments.fetch_add(cmdbufs.size(), std::memory_order_relaxed);
    recorded_submissions.fetch_add(1, std::memory_order_relaxed);
}

u64 Scheduler::SubmitExecution(SubmitInfo& info) {
    PaceSubmitDepth();
    if (tls_stream != nullptr) {
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true)) {
            std::printf("Pass pool: a submission from inside a pass (its segment is sealed early)\n");
            void* frames[24];
            const int depth = ::backtrace(frames, 24);
            std::fflush(stdout);
            ::backtrace_symbols_fd(frames, depth, 1);
        }
        SealStream(); // the submission takes the pass worker's segment
    }
    ProducerScope producer{*this, "SubmitExecution"};
    if (PassMt::Enabled()) {
        PassMt::FinishSubmission(); // the submission's last pass has no later boundary
    }
    if (direct_submit_mode) {
        return SubmitDirect(info);
    }
    if (async_submit) {
        return SubmitAsync(info);
    }
    u64 tick = 0;
    {
        SubmitLock lk{submit_mutex, "scheduler.SubmitExecution"};
        tick = SubmitExecutionLocked(info);
    }
    PopPendingOperations();
    return tick;
}

u64 Scheduler::SubmitExecutionLocked(SubmitInfo& info) {
    const u64 tick = work_semaphore.NextTick();
    info.scheduler_tick = tick;
    if (on_submit) {
        on_submit(info);
    }
    S().pass_split_pending = false; // the submission ends this segment anyway (BB_PASS_MT)
    EndRendering();
    CarrySuspend(false);
    if (auto* profiler = GpuProfiler::Get(); profiler && profiler->Records(this)) {
        // Until the next submission's first timestamp: mostly the GPU waiting for it.
        if (std::exchange(frame_end_submission, false)) {
            submission_in_frame = 0;
            profiler->Mark(0x5B319ull, [] {
                return std::string{"(after a frame's last submission: presenter, GPU idle)"};
            });
        } else {
            // Numbered within the frame: which of the frame's submissions the GPU waits after.
            const u32 n = std::min(submission_in_frame++, 15u);
            profiler->Mark(0x5B320ull + n, [n] {
                return fmt::format("(between submissions: GPU idle, after submission {})", n);
            });
        }
    }
    SyncRecording();
    // Guest memory copies into staging this submission reads (copy threads).
    WaitHostCopies();
    S().resume_rendering = false;
    // The segments' command buffers in stream order (the recording threads are idle).
    std::array<vk::CommandBuffer, MaxSegments> cmdbufs;
    u32 count = 0;
    if (workers.empty()) {
        cmdbufs[count++] = current_cmdbuf;
    } else {
        for (u32 i = 0; i <= current_segment; ++i) {
            if (batch->segments[i]) {
                cmdbufs[count++] = batch->segments[i];
            }
        }
    }
    for (u32 i = 0; i < count; ++i) {
        NoteStreamEnd(cmdbufs[i]);
        Check(cmdbufs[i].end());
    }
    info.AddSignal(work_semaphore.Handle(), tick);
    QueueSubmit({cmdbufs.data(), count}, info);
    NoteSubmitted(tick);
    RunSubmissionDeferred(batch->seq, tick);
    // No semaphore query here (an ioctl per submission): PopPendingOperations asks when an
    // operation waits, the GPU signal thread on every fence.
    AllocateWorkerCommandBuffers();
    if (auto* profiler = GpuProfiler::Get(); profiler && profiler->Records(this)) {
        profiler->Mark(0x5B318ull, [] { // as in SubmitAsync
            return std::string{"(submission start: copies and barriers before its first mark)"};
        });
    }
    CarryResume(false);
    return tick;
}

u64 Scheduler::SubmitAsync(SubmitInfo& info) {
    // BB_SUBMIT_ORDER: the tick, the submit callback (sparse binds take their memory tick there),
    // the ordered task and the batch that names the next submission's tick under one lock. Two
    // producers otherwise enqueue in the other order than they took their ticks: the queue then
    // signals a lower timeline value after a higher one, and a bindSparse may wait for a signal
    // behind it.
    std::unique_lock order_lock = submit_order.Lock();
    const u64 tick = work_semaphore.NextTick();
    info.scheduler_tick = tick;
    if (on_submit) {
        BB_SECTION(SubmitCallback);
        on_submit(info);
    }
    S().pass_split_pending = false; // the submission ends this segment anyway (BB_PASS_MT)
    EndRendering();
    CarrySuspend(false);
    if (auto* profiler = GpuProfiler::Get(); profiler && profiler->Records(this)) {
        if (std::exchange(frame_end_submission, false)) {
            submission_in_frame = 0;
            profiler->Mark(0x5B319ull, [] {
                return std::string{"(after a frame's last submission: presenter, GPU idle)"};
            });
        } else {
            // Numbered within the frame: which of the frame's submissions the GPU waits after.
            const u32 n = std::min(submission_in_frame++, 15u);
            profiler->Mark(0x5B320ull + n, [n] {
                return fmt::format("(between submissions: GPU idle, after submission {})", n);
            });
        }
    }
    S().resume_rendering = false;
    // Every segment's command buffer is ended by its recording thread (the pool is its own);
    // MaybeSplit ended the earlier ones. A direct segment is this thread's.
    {
        BB_SECTION(SubmitRecord);
        if (direct_segment) {
            NoteStreamEnd(current_cmdbuf);
            Check(current_cmdbuf.end());
            current_cmdbuf = vk::CommandBuffer{};
            direct_mode = false;
            direct_segment = false;
        } else {
            Record([stream = crumb_stream, end_id = NoteStreamEndId()](vk::CommandBuffer cmdbuf) { MarkCommandStreamEnd(cmdbuf, stream, end_id); Check(cmdbuf.end()); });
        }
    }
    // Guest memory copies into staging this submission reads: on the copy threads by then.
    BbCopy::FlushBatch();
    if (!instance.IsIntegrated()) {
        VideoCore::DrainHostWriteCombine();
    }
    info.AddSignal(work_semaphore.Handle(), tick);
    // Goes out once the commands handed over before it are recorded (an ordered task: in order
    // with the other submissions and after the copies and signals queued before it).
    RecordOrdered([this, submitted = batch, info = std::move(info), tick]() mutable {
        NoteOrderedStage(1, tick); // host copies
        BbCopy::WaitAsync();
        NoteOrderedStage(2, tick); // submit_mutex
        std::array<vk::CommandBuffer, MaxSegments> cmdbufs;
        u32 count = 0;
        for (const auto cmdbuf : submitted->segments) {
            if (cmdbuf) {
                cmdbufs[count++] = cmdbuf;
            }
        }
        {
            SubmitLock lk{submit_mutex, "scheduler.ordered-submit"};
            NoteOrderedStage(3, tick); // vkQueueSubmit2 (and the sparse binds before it)
            QueueSubmit({cmdbufs.data(), count}, info);
        }
        NoteOrderedStage(4, tick); // timeline, deferred callbacks, free list
        BbTimeline::Note(BbTimeline::VulkanSubmit, tick, 2); // the actual vkQueueSubmit
        NoteSubmitted(tick);
        RunSubmissionDeferred(submitted->seq, tick);
        std::scoped_lock lk{recorder_mutex};
        free_batches.push_back(submitted);
        NoteOrderedStage(0, 0);
    });
    {
        BB_SECTION(SubmitKick);
        KickRecording(true);
    }
    {
        BB_SECTION(SubmitAlloc);
        AllocateWorkerCommandBuffers();
    }
    // BB_GPU_PROFILE: the next submission's first command, so that the gap above holds only the
    // GPU's time between submissions; what comes before its first mark is the work recorded
    // outside passes and dispatches (copies, uploads, barriers).
    if (auto* profiler = GpuProfiler::Get(); profiler && profiler->Records(this)) {
        profiler->Mark(0x5B318ull, [] {
            return std::string{"(submission start: copies and barriers before its first mark)"};
        });
    }
    CarryResume(false);
    // The batch (and so the next tick's "current" value) is named above; the deferred operations
    // here may record (a job's binds) and must not hold another producer out of its submission.
    if (order_lock.owns_lock()) {
        order_lock.unlock();
    }
    {
        BB_SECTION(SubmitPop);
        PopPendingOperations();
    }
    return tick;
}


void Scheduler::InitDirectSubmitPool() {
    const vk::Device device = instance.GetDevice();
    const u32 family = instance.GetGraphicsQueueFamilyIndex();
    direct_submit_pool = std::make_unique<DirectSubmitPool>();
    for (u32 i = 0; i < kBatchPoolSize; ++i) {
        const auto [pool_res, pool] = device.createCommandPool({
            .flags = vk::CommandPoolCreateFlagBits::eTransient,
            .queueFamilyIndex = family,
        });
        ASSERT_MSG(pool_res == vk::Result::eSuccess, "direct submit command pool: {}",
                   vk::to_string(pool_res));
        SetObjectName(device, pool, "DirectSubmitBatchPool {}", i);

        std::array<vk::CommandBuffer, 2> cbs{};
        const vk::CommandBufferAllocateInfo alloc_info{
            .commandPool = pool,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = 2u,
        };
        const vk::Result alloc_res = device.allocateCommandBuffers(&alloc_info, cbs.data());
        ASSERT_MSG(alloc_res == vk::Result::eSuccess, "direct submit command buffers: {}",
                   vk::to_string(alloc_res));
        SetObjectName(device, cbs[0], "DirectSubmitBatch {}: pre_cmdbuf", i);
        SetObjectName(device, cbs[1], "DirectSubmitBatch {}: main_cmdbuf", i);
        direct_submit_pool->BatchAt(i).InitHandles(i, pool, cbs[0], cbs[1]);
    }

    DirectSubmitHooks hooks{};
    hooks.on_worker_start = [] {
        BbThreads::gpu_side_helper = true;
        Common::SetCurrentThreadName("bb:VkSubmit");
        BbThreads::MakeCritical();
    };
    hooks.reset_pool = [this](DirectSubmitBatch& b) {
        if (b.pool) {
            Check<"reset direct submit pool">(instance.GetDevice().resetCommandPool(b.pool, {}));
        }
    };
    hooks.submit_batch = [this](DirectSubmitBatch& b) {
        const u64 tick = b.timeline_tick;
        const bool trace_lat = SubmitLatencyTraceEnabled();
        NoteOrderedStage(1, tick);
        if (!SubmitLatencyBoundEnabled() || b.needs_copy_wait || BbCopy::Pending() != 0u) {
            const u64 copy_t0 = trace_lat ? SubmitLatencyTrace::NowNs() : 0ull;
            BbCopy::WaitAsync();
            if (trace_lat) [[unlikely]] {
                const u64 copy_t1 = SubmitLatencyTrace::NowNs();
                if (copy_t1 >= copy_t0) {
                    SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::WaitCopy,
                                                 copy_t1 - copy_t0);
                }
            }
        } else if (trace_lat) [[unlikely]] {
            SubmitLatencyTrace::RecordUs(SubmitLatencyTrace::Metric::WaitCopy, 0u);
        }
        NoteOrderedStage(2, tick);
        SubmitInfo& info = direct_submit_infos[b.pool_index];
        u64 post_submit_ns = 0ull;
        {
            const u64 lock_t0 = trace_lat ? SubmitLatencyTrace::NowNs() : 0ull;
            SubmitLock lk{submit_mutex, "scheduler.direct-submit"};
            if (trace_lat) [[unlikely]] {
                const u64 lock_t1 = SubmitLatencyTrace::NowNs();
                if (lock_t1 >= lock_t0) {
                    SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::SubmitLock,
                                                 lock_t1 - lock_t0);
                }
            }
            NoteOrderedStage(3, tick);
            const u64 sub_t0 = trace_lat ? SubmitLatencyTrace::NowNs() : 0ull;
            QueueSubmit(b.SubmittedCommandBuffers(), info);
            if (trace_lat) [[unlikely]] {
                post_submit_ns = SubmitLatencyTrace::NowNs();
                if (post_submit_ns >= sub_t0) {
                    SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::VkSubmit,
                                                 post_submit_ns - sub_t0);
                }
                SubmitLatencyTrace::NoteSubmitReturnedNs(post_submit_ns);
            }
        }
        info.before_submit.clear();
        NoteOrderedStage(4, tick);
        BbTimeline::Note(BbTimeline::VulkanSubmit, tick, 2);
        NoteSubmitted(tick);
        RunSubmissionDeferred(b.batch_seq, tick);
        if (trace_lat && post_submit_ns != 0ull) [[unlikely]] {
            const u64 notify_done_ns = SubmitLatencyTrace::NowNs();
            if (notify_done_ns >= post_submit_ns) {
                SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::SubmitToNotify,
                                             notify_done_ns - post_submit_ns);
            }
        }
        NoteOrderedStage(0, 0);
    };
    hooks.submit_batches = [this](std::span<DirectSubmitBatch* const> batches) {
        QueueSubmitBatch(batches);
    };
    hooks.has_urgent_waiter = [this]() -> bool {
        return HasUrgentSubmitWaiters();
    };
    hooks.query_completed_tick = [this]() -> u64 {
        work_semaphore.Refresh();
        const u64 done = work_semaphore.KnownGpuTick();
        if (submit_coalescer != nullptr && done != 0ull) {
            submit_coalescer->OnTickCompleted(done);
        }
        return done;
    };
    hooks.wait_for_tick = [this](u64 t) {
        work_semaphore.Wait(t);
        const u64 done = work_semaphore.KnownGpuTick();
        if (submit_coalescer != nullptr && done != 0ull) {
            submit_coalescer->OnTickCompleted(done);
        }
    };

    direct_submit_pool->Start(std::move(hooks));
    next_direct_batch_seq = 1;
    current_batch_seq.store(next_direct_batch_seq, std::memory_order_release);
    active_direct_batch =
        SubmitCoalesceMultiEnabled() ? nullptr : direct_submit_pool->AcquireFreeBatch();
    current_cmdbuf = vk::CommandBuffer{};
    direct_prelude_open = false;
    direct_records_in_batch = 0;
    S().segment_bytes = 0;
    S().pass_split_pending = false;
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    std::printf("GPU: direct command recording + bb:VkSubmit (%u DirectSubmitBatch slots, BB_VK_DIRECT_SUBMIT)\n",
                kBatchPoolSize);
}

void Scheduler::ShutdownDirectSubmitPool() {
    if (!direct_submit_pool) {
        return;
    }
    if (active_direct_batch != nullptr &&
        (active_direct_batch->pre_open || active_direct_batch->main_open ||
         !active_direct_batch->ordered_cbs.empty() ||
         !active_direct_batch->extra_primary_cbs.empty() ||
         !active_direct_batch->deferred_cleanups.empty())) {
        Finish();
    } else {
        direct_submit_pool->Drain();
    }
    direct_submit_pool->Shutdown();
    current_cmdbuf = vk::CommandBuffer{};
    active_direct_batch = nullptr;
    const vk::Device device = instance.GetDevice();
    for (u32 i = 0; i < kBatchPoolSize; ++i) {
        DirectSubmitBatch& b = direct_submit_pool->BatchAt(i);
        for (auto& cleanup : b.deferred_cleanups) {
            if (cleanup) {
                cleanup();
            }
        }
        b.deferred_cleanups.clear();
        if (b.pool) {
            device.destroyCommandPool(b.pool);
            b.pool = vk::CommandPool{};
        }
    }
    direct_submit_pool.reset();
}

vk::CommandBuffer Scheduler::EnsureDirectPreOpen() {
    if (active_direct_batch == nullptr) [[unlikely]] {
        active_direct_batch = direct_submit_pool->AcquireFreeBatch();
    }
    return active_direct_batch->EnsurePreOpen([](vk::CommandBuffer pre) {
        Check(pre.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit}));
        if (DynCheck::Enabled()) {
            DynCheck::Begin(pre);
        }
    });
}

vk::CommandBuffer Scheduler::EnsureDirectMainOpen() {
    if (active_direct_batch == nullptr) [[unlikely]] {
        active_direct_batch = direct_submit_pool->AcquireFreeBatch();
    }
    const vk::Device device = instance.GetDevice();
    current_cmdbuf = active_direct_batch->EnsureMainOpen(
        [device](vk::CommandPool pool) {
            vk::CommandBuffer extra_main{};
            const vk::CommandBufferAllocateInfo alloc_info{
                .commandPool = pool,
                .level = vk::CommandBufferLevel::ePrimary,
                .commandBufferCount = 1u,
            };
            const vk::Result res = device.allocateCommandBuffers(&alloc_info, &extra_main);
            ASSERT_MSG(res == vk::Result::eSuccess, "direct continuation cmdbuf: {}",
                       vk::to_string(res));
            return extra_main;
        },
        [](vk::CommandBuffer cb) {
            Check(cb.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit}));
            if (DynCheck::Enabled()) {
                DynCheck::Begin(cb);
            }
        });
    return current_cmdbuf;
}

void Scheduler::EmitDirectPreBarrierAndEnd(vk::CommandBuffer pre) {
    const vk::MemoryBarrier2 barrier =
        GameVkDirect::VkNarrowBarriersEnabled()
            ? GameVkDirect::MakeNarrowPrePassBarrier()
            : vk::MemoryBarrier2{
                  .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                  .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
                  .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                  .dstAccessMask =
                      vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
              };
    pre.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
    NoteStreamEnd(pre);
    Check(pre.end());
}

u64 Scheduler::SubmitDirect(SubmitInfo& info) {
    std::unique_lock order_lock = submit_order.Lock();
    const u64 tick = work_semaphore.NextTick();
    info.scheduler_tick = tick;
    if (on_submit) {
        BB_SECTION(SubmitCallback);
        on_submit(info);
    }
    S().pass_split_pending = false;
    EndRendering();
    CarrySuspend(false);
    const bool is_frame_end = std::exchange(frame_end_submission, false);
    if (auto* profiler = GpuProfiler::Get(); profiler && profiler->Records(this)) {
        if (is_frame_end) {
            submission_in_frame = 0;
            profiler->Mark(0x5B319ull, [] {
                return std::string{"(after a frame's last submission: presenter, GPU idle)"};
            });
        } else {
            const u32 n = std::min(submission_in_frame++, 15u);
            profiler->Mark(0x5B320ull + n, [n] {
                return fmt::format("(between submissions: GPU idle, after submission {})", n);
            });
        }
    }
    S().resume_rendering = false;

    DirectSubmitBatch* submitted = active_direct_batch;
    if (submitted == nullptr) [[unlikely]] {
        submitted = direct_submit_pool->AcquireFreeBatch();
    }
    {
        BB_SECTION(SubmitRecord);
        (void)submitted->Finalize(
            [this](vk::CommandBuffer pre) { EmitDirectPreBarrierAndEnd(pre); },
            [this](vk::CommandBuffer main_cb) {
                NoteStreamEnd(main_cb);
                Check(main_cb.end());
            });
        current_cmdbuf = vk::CommandBuffer{};
        active_direct_batch = nullptr;
        direct_prelude_open = false;
        direct_records_in_batch = 0;
    }

    BbCopy::FlushBatch();
    const bool copy_pending = (BbCopy::Pending() != 0u);
    info.AddSignal(work_semaphore.Handle(), tick);

    const u64 submitted_seq = next_direct_batch_seq++;
    current_batch_seq.store(next_direct_batch_seq, std::memory_order_release);
    submitted->timeline_tick = tick;
    submitted->batch_seq = submitted_seq;
    submitted->is_frame_end = is_frame_end;
    submitted->needs_copy_wait = copy_pending;

    SubmitInfo& slot = direct_submit_infos[submitted->pool_index];
    slot.wait_semas = info.wait_semas;
    slot.wait_ticks = info.wait_ticks;
    slot.signal_semas = info.signal_semas;
    slot.signal_ticks = info.signal_ticks;
    slot.fence = info.fence;
    slot.num_wait_semas = info.num_wait_semas;
    slot.num_signal_semas = info.num_signal_semas;
    slot.submit_kind = info.submit_kind;
    slot.present_id = info.present_id;
    slot.scheduler_tick = info.scheduler_tick;
    slot.before_submit.swap(info.before_submit);
    info.before_submit.clear();

    if (!instance.IsIntegrated()) {
        VideoCore::DrainHostWriteCombine();
    }
    direct_submit_pool->EnqueueSubmit(submitted);
    {
        BB_SECTION(SubmitAlloc);
        if (!SubmitCoalesceMultiEnabled() || PassPreludeEnabled() || CopyShaderPreludeEnabled()) {
            active_direct_batch = direct_submit_pool->AcquireFreeBatch();
        }
        S().segment_bytes = 0;
        S().pass_split_pending = false;
        S().dynamic_state.Invalidate();
        InvalidateCommandDedup();
    }
    if (auto* profiler = GpuProfiler::Get(); profiler && profiler->Records(this)) {
        profiler->Mark(0x5B318ull, [] {
            return std::string{"(submission start: copies and barriers before its first mark)"};
        });
    }
    CarryResume(false);
    if (order_lock.owns_lock()) {
        order_lock.unlock();
    }
    {
        BB_SECTION(SubmitPop);
        PopPendingOperations();
    }
    return tick;
}

void Scheduler::QueueSubmitBatch(std::span<DirectSubmitBatch* const> batches) {
    if (batches.empty()) {
        return;
    }
    const u32 count = static_cast<u32>(std::min<std::size_t>(batches.size(), kBatchPoolSize));
    const bool latency_bound = SubmitLatencyBoundEnabled();
    const bool trace_latency = SubmitLatencyTraceEnabled();

    u64 max_tick = 0;
    std::size_t total_cbs = 0;
    bool any_needs_copy_wait = false;
    for (u32 i = 0; i < count; ++i) {
        max_tick = std::max(max_tick, batches[i]->timeline_tick);
        total_cbs += batches[i]->SubmittedCommandBuffers().size();
        any_needs_copy_wait |= batches[i]->needs_copy_wait;
    }

    NoteOrderedStage(1, max_tick);
    if (!latency_bound || any_needs_copy_wait || BbCopy::Pending() != 0u) {
        const u64 copy_t0 = trace_latency ? SubmitLatencyTrace::NowNs() : 0ull;
        BbCopy::WaitAsync();
        if (trace_latency) [[unlikely]] {
            const u64 copy_t1 = SubmitLatencyTrace::NowNs();
            if (copy_t1 >= copy_t0) {
                SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::WaitCopy,
                                             copy_t1 - copy_t0);
            }
        }
    } else if (trace_latency) [[unlikely]] {
        SubmitLatencyTrace::RecordUs(SubmitLatencyTrace::Metric::WaitCopy, 0u);
    }
    NoteOrderedStage(2, max_tick);

    std::array<std::array<vk::SemaphoreSubmitInfo, SubmitInfo::MaxSemaphores>, kBatchPoolSize> waits;
    std::array<std::array<vk::SemaphoreSubmitInfo, SubmitInfo::MaxSemaphores>, kBatchPoolSize> signals;
    std::array<vk::LatencySubmissionPresentIdNV, kBatchPoolSize> latency_ids;
    std::array<vk::SubmitInfo2, kBatchPoolSize> submits;

    constexpr std::size_t kStackCbCap = kBatchPoolSize * 16u;
    std::array<vk::CommandBufferSubmitInfo, kStackCbCap> stack_cb_infos;
    std::vector<vk::CommandBufferSubmitInfo> heap_cb_infos;
    vk::CommandBufferSubmitInfo* cb_infos_base = stack_cb_infos.data();
    if (total_cbs > kStackCbCap) [[unlikely]] {
        heap_cb_infos.resize(total_cbs);
        cb_infos_base = heap_cb_infos.data();
    }

    auto& low_latency = LowLatency::Get();
    const bool ll_avail = renders_frames && low_latency.Available();
    const bool ll_reflex = low_latency.GetBackend() == LowLatency::Backend::Reflex;
    const bool narrow_waits = GameVkDirect::VkNarrowBarriersEnabled();

    std::size_t cb_cursor = 0;
    for (u32 i = 0; i < count; ++i) {
        DirectSubmitBatch* const b = batches[i];
        SubmitInfo& info = direct_submit_infos[b->pool_index];
        for (u32 w = 0; w < info.num_wait_semas; ++w) {
            waits[i][w] = vk::SemaphoreSubmitInfo{
                .semaphore = info.wait_semas[w],
                .value = info.wait_ticks[w],
                .stageMask = GameVkDirect::SelectSubmitWaitStageMask(
                    info.submit_kind == SubmitKind::Present, w, info.wait_ticks[w], narrow_waits),
            };
        }
        for (u32 s = 0; s < info.num_signal_semas; ++s) {
            signals[i][s] = vk::SemaphoreSubmitInfo{
                .semaphore = info.signal_semas[s],
                .value = info.signal_ticks[s],
                .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
            };
        }
        const auto cbs = b->SubmittedCommandBuffers();
        vk::CommandBufferSubmitInfo* const cb_start = cb_infos_base + cb_cursor;
        for (const vk::CommandBuffer cb : cbs) {
            cb_infos_base[cb_cursor++] = vk::CommandBufferSubmitInfo{.commandBuffer = cb};
        }
        if (ll_avail && info.present_id == 0) {
            info.present_id = low_latency.RenderPresentId();
            low_latency.RenderSubmitStart();
        }
        latency_ids[i] = vk::LatencySubmissionPresentIdNV{.presentID = info.present_id};
        submits[i] = vk::SubmitInfo2{
            .pNext = (info.present_id != 0 && ll_reflex) ? &latency_ids[i] : nullptr,
            .waitSemaphoreInfoCount = info.num_wait_semas,
            .pWaitSemaphoreInfos = waits[i].data(),
            .commandBufferInfoCount = static_cast<u32>(cbs.size()),
            .pCommandBufferInfos = cb_start,
            .signalSemaphoreInfoCount = info.num_signal_semas,
            .pSignalSemaphoreInfos = signals[i].data(),
        };
    }

    const bool sync_diag = SubmitSync::Enabled();
    const auto bounded_batches = batches.first(count);

    const DirectSubmitSliceOutcome outcome = ExecuteDirectSubmitBatchSlices(
        bounded_batches, latency_bound, trace_latency,
        [&](u32 idx) noexcept -> bool {
            return !direct_submit_infos[bounded_batches[idx]->pool_index].before_submit.empty();
        },
        [&](u32 idx) noexcept -> vk::Fence {
            return direct_submit_infos[bounded_batches[idx]->pool_index].fence;
        },
        [&](u32 idx) noexcept -> bool {
            const DirectSubmitBatch* const b = bounded_batches[idx];
            return b->is_frame_end || b->urgent_flush || HasUrgentSubmitWaiters();
        },
        [&](u32 begin, u32 end, bool trace_lat, auto&& body) -> vk::Result {
            const u64 slice_tick = bounded_batches[end - 1u]->timeline_tick;
            const u64 lock_t0 = trace_lat ? SubmitLatencyTrace::NowNs() : 0ull;
            SubmitLock lk{submit_mutex, "scheduler.direct-submit-batch"};
            NoteOrderedStage(3, slice_tick);
            const GameVkDirect::DirectProfScope bine_queue_submit_prof{
                GameVkDirect::DirectProf::QueueSubmit};
            SubmitLock queue_lock{QueueMutex(), "scheduler.queue-submit-batch"};
            if (trace_lat) [[unlikely]] {
                const u64 lock_t1 = SubmitLatencyTrace::NowNs();
                if (lock_t1 >= lock_t0) {
                    SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::SubmitLock,
                                                 lock_t1 - lock_t0);
                }
            }
            (void)begin;
            return body();
        },
        [&](u32 begin, u32 end, vk::Fence fence, bool trace_lat, u64& out_post_submit_ns) -> vk::Result {
            for (u32 k = begin; k < end; ++k) {
                SubmitInfo& info = direct_submit_infos[bounded_batches[k]->pool_index];
                for (auto& operation : info.before_submit) {
                    operation();
                }
                if (sync_diag) {
                    SubmitSync::Record(instance.GetDevice(), instance.GetGraphicsQueue(),
                                       info.submit_kind, {waits[k].data(), info.num_wait_semas},
                                       {signals[k].data(), info.num_signal_semas});
                }
            }
            const u64 sub_t0 = trace_lat ? SubmitLatencyTrace::NowNs() : 0ull;
            vk::Result sub_res = vk::Result::eSuccess;
            {
                BbStats::VkMemTimer timer{BbStats::t_vk_submit, BbStats::n_vk_submit};
                sub_res = instance.GetGraphicsQueue().submit2(
                    vk::ArrayProxy<const vk::SubmitInfo2>{end - begin, submits.data() + begin},
                    fence);
            }
            if (trace_lat) [[unlikely]] {
                out_post_submit_ns = SubmitLatencyTrace::NowNs();
                if (out_post_submit_ns >= sub_t0) {
                    SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::VkSubmit,
                                                 out_post_submit_ns - sub_t0);
                }
                if (sub_res == vk::Result::eSuccess) {
                    SubmitLatencyTrace::NoteSubmitReturnedNs(out_post_submit_ns);
                }
            }
            return sub_res;
        },
        [&](u32 idx) noexcept {
            direct_submit_infos[bounded_batches[idx]->pool_index].before_submit.clear();
        },
        [&](u32 begin, u32 end, u64 slice_max_tick, u64 post_submit_ns) {
            NoteOrderedStage(4, slice_max_tick);
            BbTimeline::Note(BbTimeline::VulkanSubmit, slice_max_tick, 2);
            NoteSubmitted(slice_max_tick);
            RunSubmissionDeferredBatch(bounded_batches.subspan(begin, end - begin));
            if (trace_latency && post_submit_ns != 0ull) [[unlikely]] {
                const u64 notify_done_ns = SubmitLatencyTrace::NowNs();
                if (notify_done_ns >= post_submit_ns) {
                    SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::SubmitToNotify,
                                                 notify_done_ns - post_submit_ns);
                }
            }
        });

    if (outcome.submitted_cb_count != 0u) {
        recorded_segments.fetch_add(outcome.submitted_cb_count, std::memory_order_relaxed);
    }
    if (outcome.submit_calls != 0u) {
        recorded_submissions.fetch_add(outcome.submit_calls, std::memory_order_relaxed);
    }
    NoteOrderedStage(0, 0);
    if (outcome.result == vk::Result::eErrorDeviceLost) {
        Breadcrumbs::ReportDeviceLost("submit");
    }
    Check<"submit commands">(outcome.result);
}

void Scheduler::DeferBatchCleanup(std::function<void()> bine_cleanup) {
    if (!bine_cleanup) {
        return;
    }
    if (direct_submit_mode && direct_submit_pool) {
        ProducerScope bine_producer{*this, "DeferBatchCleanup"};
        if (active_direct_batch == nullptr) [[unlikely]] {
            active_direct_batch = direct_submit_pool->AcquireFreeBatch();
        }
        active_direct_batch->deferred_cleanups.push_back(std::move(bine_cleanup));
        return;
    }
    DeferOperation([fn = std::move(bine_cleanup)]() mutable { fn(); });
}

void Scheduler::SubmitExternalPrimaryCommandBuffers(std::span<const vk::CommandBuffer> bine_cbs) {
    bool has_valid = false;
    for (const vk::CommandBuffer cb : bine_cbs) {
        if (cb) {
            has_valid = true;
            break;
        }
    }
    if (!has_valid) {
        return;
    }
    if (S().secondary) [[unlikely]] {
        VkGameSecondaries::NoteAbort(VkGameSecondaries::AbortReason::Submission);
        S().secondary_abort = true;
        (void)EndSecondary(S().render_state);
    }
    if (tls_stream != nullptr) {
        SealStream();
    }
    if (S().is_rendering) {
        const RenderState open_state = S().render_state;
        EndRendering();
        ResumeRendering(open_state);
    }

    if (direct_submit_mode) {
        ProducerScope bine_producer{*this, "SubmitExternalPrimaryCommandBuffers"};
        CarrySuspend(false);
        if (active_direct_batch == nullptr) [[unlikely]] {
            active_direct_batch = direct_submit_pool->AcquireFreeBatch();
        }
        active_direct_batch->AppendExternalPrimaryCommandBuffers(
            bine_cbs, [this](vk::CommandBuffer main_cb) {
                NoteStreamEnd(main_cb);
                Check(main_cb.end());
            });
        current_cmdbuf = vk::CommandBuffer{};
        direct_prelude_open = false;
        ++direct_records_in_batch;
        S().dynamic_state.Invalidate();
        InvalidateCommandDedup();
        V2SetSkip::Invalidate();
        CarryResume(false);
        return;
    }

    if (!workers.empty() && async_submit &&
        current_segment + bine_cbs.size() + 2 < MaxSegments &&
        !BbToggle::Disabled(BbToggle::ThreadedRecording)) {
        ProducerScope bine_producer{*this, "SubmitExternalPrimaryCommandBuffers"};
        CarrySuspend(false);
        if (direct_segment) {
            NoteStreamEnd(current_cmdbuf);
            Check(current_cmdbuf.end());
            current_cmdbuf = vk::CommandBuffer{};
            direct_mode = false;
            direct_segment = false;
            ++current_segment;
        } else if (batch->handed[current_segment] != 0 || !S().full_chunks.empty() ||
                   !CurrentChunk().Empty()) {
            Record([stream = crumb_stream, end_id = NoteStreamEndId()](vk::CommandBuffer cmdbuf) {
                MarkCommandStreamEnd(cmdbuf, stream, end_id);
                Check(cmdbuf.end());
            });
            HandOver();
            ++current_segment;
        }
        for (const vk::CommandBuffer cb : bine_cbs) {
            if (cb) {
                batch->segments[current_segment++] = cb;
            }
        }
        batch->segments[current_segment] = vk::CommandBuffer{};
        S().segment_bytes = 0;
        S().pass_split_pending = false;
        active_worker.store(current_segment % workers.size(), std::memory_order_relaxed);
        S().dynamic_state.Invalidate();
        InvalidateCommandDedup();
        V2SetSkip::Invalidate();
        CarryResume(false);
        return;
    }

    // Fallback when BB_VK_DIRECT_SUBMIT=0 without segment room or without async_submit:
    // flush current recorded commands first, then submit the external primary CBs in queue order.
    Flush();
    std::vector<vk::CommandBuffer> ext_vec;
    ext_vec.reserve(bine_cbs.size());
    for (const vk::CommandBuffer cb : bine_cbs) {
        if (cb) {
            ext_vec.push_back(cb);
        }
    }
    if (async_submit) {
        std::unique_lock order_lock = submit_order.Lock();
        const u64 tick = work_semaphore.NextTick();
        SubmitInfo ext_info{};
        ext_info.scheduler_tick = tick;
        if (on_submit) {
            on_submit(ext_info);
        }
        BbCopy::FlushBatch();
        ext_info.AddSignal(work_semaphore.Handle(), tick);
        RecordOrdered([this, ext_vec = std::move(ext_vec), ext_info = std::move(ext_info),
                       tick]() mutable {
            NoteOrderedStage(1, tick);
            BbCopy::WaitAsync();
            NoteOrderedStage(2, tick);
            {
                SubmitLock lk{submit_mutex, "scheduler.external-submit"};
                NoteOrderedStage(3, tick);
                QueueSubmit(ext_vec, ext_info);
            }
            NoteOrderedStage(4, tick);
            BbTimeline::Note(BbTimeline::VulkanSubmit, tick, 2);
            NoteSubmitted(tick);
            NoteOrderedStage(0, 0);
        });
        KickRecording(true);
    } else {
        SubmitLock lk{submit_mutex, "scheduler.external-submit"};
        const u64 tick = work_semaphore.NextTick();
        SubmitInfo ext_info{};
        ext_info.scheduler_tick = tick;
        if (on_submit) {
            on_submit(ext_info);
        }
        WaitHostCopies();
        ext_info.AddSignal(work_semaphore.Handle(), tick);
        QueueSubmit(ext_vec, ext_info);
        NoteSubmitted(tick);
    }
    S().dynamic_state.Invalidate();
    InvalidateCommandDedup();
    V2SetSkip::Invalidate();
}

void Scheduler::PriorityOpsThread(std::stop_token stop) {
    Common::SetCurrentThreadName("bb:SchedOps");
    while (true) {
        PendingOp op;
        {
            std::unique_lock lk{priority_ops_mutex};
            if (!priority_ops_cv.wait(lk, stop, [this] { return !priority_ops.empty(); })) {
                return;
            }
            op = std::move(priority_ops.front());
            priority_ops.pop_front();
        }
        work_semaphore.Wait(op.gpu_tick);
        if (stop.stop_requested()) {
            return;
        }
        op.callback();
    }
}

} // namespace Vulkan

namespace Vulkan {

void Scheduler::ReportInStream(const char* what) {
    static std::mutex mutex;
    static std::set<std::string> seen;
    std::scoped_lock lk{mutex};
    if (seen.size() >= 16 || !seen.insert(what).second) {
        return;
    }
    std::printf("Pass pool: %s from inside a pass\n", what);
    void* frames[24];
    const int depth = ::backtrace(frames, 24);
    std::fflush(stdout);
    ::backtrace_symbols_fd(frames, depth, 1);
}

void Scheduler::ReportDirectRecording(const char* what) {
    // BB_EXP_POOL_OWNERS=1 (diagnostics): with pass workers a closing pass used to record through
    // the sequencer's direct path (direct_mode is shared, not per thread). Once per kind, with the
    // stack; a CommandBuffer() call is reported even without direct_mode (it returns the
    // sequencer's buffer).
    static const bool enabled = bb_env_on("BB_EXP_POOL_OWNERS") != 0;
    if (!enabled) {
        return;
    }
    static std::mutex mutex;
    static std::set<std::string> seen;
    std::scoped_lock lk{mutex};
    if (seen.size() >= 8 || !seen.insert(what).second) {
        return;
    }
    std::printf("Pass pool: %s from inside a pass while the sequencer records directly\n", what);
    void* frames[24];
    const int depth = ::backtrace(frames, 24);
    std::fflush(stdout);
    ::backtrace_symbols_fd(frames, depth, 1);
}

} // namespace Vulkan

namespace Vulkan {

bool Scheduler::PassPreludeEnabled() {
    static const bool on = bb_env_on("BB_PASS_PRELUDE") != 0;
    return on;
}

bool Scheduler::CopyShaderPreludeEnabled() {
    // An open prelude defers recording handoff until the pass ends, even when no copy moves.
    static const bool on = bb_env_on("BB_PASS_PRELUDE_COPY_SHADER") != 0;
    return on;
}

} // namespace Vulkan
