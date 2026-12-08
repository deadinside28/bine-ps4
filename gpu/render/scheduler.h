// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the command stream of a queue. Commands are recorded in order, by default on
// recording threads (closures handed over in chunks, segments recorded in parallel into their
// own command buffers); render passes open and close as the state asks; submissions signal a
// timeline semaphore whose ticks free deferred operations. Guest memory copies and the fences
// after them run in order with the commands (RecordOrdered).
#pragma once

#include <array>
#include "shim/bb_env.h"
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "bbport_toggles.h"
#include "common/assert.h"
#include "common/unique_function.h"
#include "render/direct_submit_batch.h"
#include "render/dynamic_state.h"
#include "render/record_chunk.h"
#include "render/submit_mutex.h"
#include "render/submit_order.h"
#include "render/vk_breadcrumbs.h"
#include "render/vk_game_secondaries.h"
#include "render/vk_submit_sync.h"
#include "vulkan/command_pool.h"
#include "vulkan/timeline.h"

namespace Vulkan {

class Instance;
class SubmitCoalescer;
struct MultiDrawState;

/// An attachment of a render pass: its view and layout, and whether (and to what) it is
/// cleared when the pass begins.
struct RenderAttachment {
    vk::ImageView image_view = {};
    vk::ImageLayout image_layout = {};
    std::array<u32, 4U> clear_value; ///< color bits; depth: [0] float bits, [1] stencil
    union {
        u32 is_clear; ///< color: cleared
        struct {
            u8 has_depth;
            u8 depth_clear;
            u8 has_stencil;
            u8 stencil_clear;
        };
    };
};
static_assert(std::has_unique_object_representations_v<RenderAttachment>, "memcmp");

/// A render pass: compared bytewise to tell whether an open one can go on.
struct RenderState {
    std::array<RenderAttachment, 8> color_attachments;
    RenderAttachment depth_stencil_attachment;
    u16 num_color_attachments;
    u16 num_layers;
    u16 height;
    u16 width;

    bool operator==(const RenderState& bine_other) const noexcept {
        return std::memcmp(this, std::addressof(bine_other), sizeof(*this)) == 0;
    }
};
static_assert(std::has_unique_object_representations_v<RenderState>);

/// Pure state predicate for BB_SCHED_KEEP_UNUSED_COLOR_PASS: whether `bine_newState` is a
/// clear-free depth-only pass (0 color slots, or `<= cur` unbound null-view `[- ]` color slots
/// when dynamic colorWriteMaskEXT is active) sharing the exact extent, layer count, and depth
/// attachment view/layout/aspects of `bine_openColorPass`.
[[nodiscard]] inline bool IsCompatibleUnusedColorDepthState(
    const RenderState& bine_openColorPass, const RenderState& bine_newState,
    bool bine_allowNullColorSlots) noexcept {
    if (bine_openColorPass.num_color_attachments == 0 ||
        bine_newState.num_color_attachments > bine_openColorPass.num_color_attachments ||
        (bine_newState.num_color_attachments > 0 && !bine_allowNullColorSlots) ||
        bine_openColorPass.width != bine_newState.width ||
        bine_openColorPass.height != bine_newState.height ||
        bine_openColorPass.num_layers != bine_newState.num_layers) {
        return false;
    }
    bool any_live_open_color = false;
    for (u32 i = 0; i < bine_openColorPass.num_color_attachments; ++i) {
        if (bine_openColorPass.color_attachments[i].image_view) {
            any_live_open_color = true;
            break;
        }
    }
    if (!any_live_open_color) {
        return false;
    }
    for (u32 i = 0; i < bine_newState.num_color_attachments; ++i) {
        if (bine_newState.color_attachments[i].image_view ||
            bine_newState.color_attachments[i].is_clear != 0) {
            return false;
        }
    }
    const RenderAttachment& cur_ds = bine_openColorPass.depth_stencil_attachment;
    const RenderAttachment& new_ds = bine_newState.depth_stencil_attachment;
    return bool(cur_ds.image_view) && cur_ds.image_view == new_ds.image_view &&
           cur_ds.image_layout == new_ds.image_layout &&
           cur_ds.has_depth == new_ds.has_depth &&
           cur_ds.has_stencil == new_ds.has_stencil &&
           new_ds.depth_clear == 0 && new_ds.stencil_clear == 0;
}

/// Clears the clear flags and clear values of an open pass's stored state. A pass consumes its
/// clears when it begins; a later BeginRendering of the same attachments must not see them as a
/// different state, or it would close and re-begin the pass (and clear again). has_depth and
/// has_stencil share their bytes with is_clear on the depth/stencil attachment: only the clear
/// flags and values are touched here.
inline void NormalizeOpenRenderState(RenderState& bine_state) noexcept {
    for (auto& bine_color : bine_state.color_attachments) {
        bine_color.is_clear = 0;
        bine_color.clear_value = {};
    }
    bine_state.depth_stencil_attachment.depth_clear = 0;
    bine_state.depth_stencil_attachment.stencil_clear = 0;
    bine_state.depth_stencil_attachment.clear_value = {};
}

/// What a submission waits for and signals besides the scheduler's own timeline tick.
struct SubmitInfo {
    static constexpr u32 MaxSemaphores = 4;
    std::array<vk::Semaphore, MaxSemaphores> wait_semas{};
    std::array<u64, MaxSemaphores> wait_ticks{};
    std::array<vk::Semaphore, MaxSemaphores> signal_semas{};
    std::array<u64, MaxSemaphores> signal_ticks{};
    vk::Fence fence{};
    u32 num_wait_semas = 0;
    u32 num_signal_semas = 0;
    /// BB_SUBMIT_SYNC_LOG: what the submission is, for the queue-wait report.
    SubmitKind submit_kind = SubmitKind::Game;
    /// Low latency (render/vk_low_latency): the frame this submission draws or presents, for
    /// the driver (VK_NV_low_latency2); 0: none. The draw scheduler fills it in itself.
    u64 present_id = 0;
    /// The tick of this scheduler's timeline the submission signals. Set before the submit
    /// callback runs, so the callback (sparse binds) can tell which submission it goes out with.
    u64 scheduler_tick = 0;
    /// Queue operations that go out right before the submission, in queue order (sparse
    /// binds): with BB_ASYNC_SUBMIT the submission itself goes out later, on a recording thread.
    std::vector<std::function<void()>> before_submit;

    /// `tick` of a timeline semaphore (1 for a binary one).
    void AddWait(vk::Semaphore bine_semaphore, u64 bine_tick = 1) {
        ASSERT(num_wait_semas < MaxSemaphores);
        wait_semas[num_wait_semas] = bine_semaphore;
        wait_ticks[num_wait_semas++] = bine_tick;
    }
    void AddSignal(vk::Semaphore bine_semaphore, u64 bine_tick = 1) {
        ASSERT(num_signal_semas < MaxSemaphores);
        signal_semas[num_signal_semas] = bine_semaphore;
        signal_ticks[num_signal_semas++] = bine_tick;
    }
    void AddSignal(vk::Fence bine_fence) {
        fence = bine_fence;
    }
};

using SubmitFunc = Common::UniqueFunction<void, SubmitInfo&>;

class Scheduler {
public:
    /// Diagnostics: steady-clock nanoseconds (ordered-submission stages).
    static u64 NowNs() noexcept;
    /// `threaded_recording`: commands passed to Record() are recorded by recording threads.
    explicit Scheduler(const Instance& bine_instance, bool bine_threadedRecording = false);
    ~Scheduler();

    /// Low latency: this scheduler's submissions draw the game's frames (the presenter's draw
    /// scheduler): they carry the frame's ID and mark the frame's first submission.
    void SetRendersFrames(bool bine_on) {
        renders_frames = bine_on;
    }

    /// Submits what was recorded (it signals the current tick, with `info`'s waits and
    /// signals); the next commands belong to the next tick. Returns the tick the submission
    /// signals: with another producer taking ticks (BB_SUBMIT_ORDER, and always possible
    /// without it), CurrentTick() read before the call may name someone else's submission.
    u64 Flush(SubmitInfo& bine_info);
    u64 Flush();
    /// Submits synchronous presentation commands while the caller already holds `submit_mutex`,
    /// deferring `PopPendingOperations()` until after `swapchain.Present` releases the lock.
    u64 FlushLocked(SubmitInfo& bine_info);

    /// Submits and waits until the GPU has run it.
    void Finish();

    /// BB_V2_READY_SUBMIT_DEPTH=N: before creating the next tick, wait until at most N ticks are
    /// in flight on the GPU. With a high Ready share a guest table write waits for a queued draw,
    /// and the recorder's run-ahead sets how far back that draw is: the cap turns those stalls
    /// into one bounded producer wait (no ordering change, only the next tick's creation is
    /// delayed).
    void PaceSubmitDepth();

    /// Waits for the GPU to complete the submissions before the current one, which is
    /// not sent: for callers that keep recording into it (the upscaler between CommandBuffer()
    /// and the end of its pass) and free resources only earlier submissions used.
    void WaitSubmittedWork() {
        const u64 bine_tick = CurrentTick();
        if (bine_tick > 1) {
            Wait(bine_tick - 1);
        }
    }

    /// Waits until the GPU has finished `tick` (submitting it first if it is the current one).
    void Wait(u64 bine_tick);

    /// Pushes/submits pending work up to `bine_targetTick` (and wakes `DirectSubmitPool` if queued)
    /// without blocking for GPU execution completion.
    void FlushToTick(u64 bine_targetTick);

    /// Wakes `bb:VkSubmit` if `DirectSubmitPool` has queued unsubmitted batches.
    void WakeDirectSubmit() noexcept;

    /// Returns queued + in-flight batch count in `DirectSubmitPool` (`0` when disabled).
    [[nodiscard]] u64 DirectPendingBatchCount() const noexcept;

    /// Runs the deferred operations whose tick the GPU has finished.
    void PopPendingOperations();

    /// Opens a render pass with `state`, unless one with exactly it is open.
    void BeginRendering(const RenderState& bine_state);

    /// BB_V2_PASS_IMAGE_FAST: a serial unique to the open render pass (a new value every
    /// BeginRendering that opens or switches a pass, and every EndRendering). A binding memo
    /// validated under one serial cannot be reused in another pass: attachments and target
    /// usage may then differ, and anything that changes an image's state ends the pass.
    [[nodiscard]] u64 RenderPassSerial() const noexcept {
        return render_pass_serial.load(std::memory_order_relaxed);
    }

    /// Closes the open render pass, if any.
    [[gnu::noinline]] void EndRendering();
    /// BB_PASS_BREAK_TRACE: names the caller of the code that just ended the pass instead.
    void SetPassEndCaller(void* bine_caller) noexcept {
        S().pass_end_caller = bine_caller;
    }
    /// BB_V2_READY_B_PASS_TRACE: a diagnostic observer called with the caller of each
    /// EndRendering that closed a pass (cheap: one null check when unset).
    static void SetPassEndObserver(void (*bine_observer)(void*)) noexcept {
        pass_end_observer = bine_observer;
    }
    /// BB_PASS_BREAK_TRACE=1 (diagnostics): who ended a render pass that began again with the same
    /// state (a break: its attachments stored and loaded again), every 5 s.
    static void TracePassBreak(void* bine_caller, u64 bine_bytes);

    /// Called at every submission, before it is prepared (it may add waits and signals).
    void SetSubmitCallback(SubmitFunc&& bine_callback) {
        on_submit = std::move(bine_callback);
    }

    /// The last render pass begun (open or not).
    const RenderState& GetRenderState() const {
        return S().render_state;
    }

    DynamicState& GetDynamicState() {
        return S().dynamic_state;
    }

    /// Returns the current command buffer for recording on the calling thread. With threaded
    /// recording this first waits until all commands passed to Record() are recorded, then
    /// records directly (Record() included, so callers may mix both) until the next
    /// KickRecording() or submission.
    [[gnu::noinline]] vk::CommandBuffer CommandBuffer() {
        ProducerScope bine_producer{*this, "CommandBuffer"};
        if (S().secondary) [[unlikely]] {
            // A secondary pass's recording is not deferred: commands are recorded straight into
            // the secondary buffer on this thread.
            InvalidateCommandDedup();
            return S().secondary_cmdbuf;
        }
        if (tls_stream != nullptr || tls_pass_worker) {
            // A stream (a pass worker's, or the main thread's in stream mode) has no direct
            // command buffer: entering direct mode here would seal its segment in the middle of
            // the pass (and a worker's buffer is the sequencer's).
            ReportInStream("CommandBuffer");
            ReportDirectRecording("CommandBuffer");
            return current_cmdbuf;
        }
        if (direct_submit_mode) {
            if (!current_cmdbuf) [[unlikely]] {
                EnsureDirectMainOpen();
            }
            ++direct_records_in_batch;
            InvalidateCommandDedup();
            return current_cmdbuf;
        }
        if (!workers.empty() && !direct_mode) {
            const bool synced = EnterDirectMode();
            if (synced || !AvoidDirectSyncEnabled()) {
                direct_recordings.fetch_add(1, std::memory_order_relaxed);
            }
            TraceDirectRecording(__builtin_return_address(0));
        }
        InvalidateCommandDedup();
        return current_cmdbuf;
    }

    /// BB_RECORDER_TRACE=1: prints the most frequent CommandBuffer() callers every 2000 calls.
    static void TraceDirectRecording(void* bine_caller);

    /// The recording side (current chunks, segments) is used by one thread at a time.
    /// A second thread inside it at once — or HandOver() entered from inside Record*() on the
    /// same thread (a fault handler) — is reported with both threads' names and this thread's
    /// stack: a null record_chunk/ordered_chunk crashed HandOver and SmallGuestCopy.
    class ProducerScope {
    public:
        ProducerScope(Scheduler& bine_scheduler, const char* bine_where) noexcept : scheduler{bine_scheduler} {
            if (ProducerCheck()) {
                Enter(bine_where);
            }
        }
        ~ProducerScope() noexcept {
            if (ProducerCheck()) {
                Leave();
            }
        }
        /// BB_PRODUCER_CHECK=1 (the launcher's crash diagnostics); off otherwise, the check
        /// costs an atomic exchange per recorded command.
        static bool ProducerCheck() noexcept {
            static const bool bine_enabled = bb_env_on("BB_PRODUCER_CHECK");
            return bine_enabled;
        }
        ProducerScope(const ProducerScope&) = delete;
        ProducerScope& operator=(const ProducerScope&) = delete;

    private:
        void Enter(const char* bine_where) noexcept;
        void Leave() noexcept;
        Scheduler& scheduler;
        const char* previous_where = nullptr;
        bool outer = false;
    };

    /// BB_PASS_PRELUDE (default off): the commands a render pass cannot hold (fills, copies, buffer
    /// updates) recorded while it is open run before it instead of ending it; the caller has made
    /// sure they touch nothing the pass used so far. One barrier follows them.
    struct PassPrelude {
        std::vector<Common::UniqueFunction<void, vk::CommandBuffer>> commands;
    };
    [[nodiscard]] static bool PassPreludeEnabled();
    [[nodiscard]] static bool CopyShaderPreludeEnabled();
    /// Records `func` into the open pass's prelude; false (nothing recorded) when there is none.
    /// The open pass's prelude takes commands now (and RecordBeforePass would succeed).
    [[nodiscard]] bool PreludeOpen() noexcept {
        if (direct_submit_mode) {
            return direct_prelude_open && S().is_rendering && !S().secondary;
        }
        return S().prelude && S().is_rendering;
    }
    /// While alive, Record() on this thread's stream goes into the open pass's prelude (a whole
    /// dispatch moved before the pass). The caller has checked PreludeOpen().
    class PreludeCapture {
    public:
        explicit PreludeCapture(Scheduler& bine_scheduler) noexcept : scheduler{bine_scheduler} {
            scheduler.S().prelude_capture = true;
        }
        ~PreludeCapture() noexcept {
            scheduler.S().prelude_capture = false;
        }
        PreludeCapture(const PreludeCapture&) = delete;
        PreludeCapture& operator=(const PreludeCapture&) = delete;

    private:
        Scheduler& scheduler;
    };
    template <typename Func>
    bool RecordBeforePass(Func&& bine_func) {
        if (direct_submit_mode) {
            if (!direct_prelude_open || !S().is_rendering || S().secondary) {
                return false;
            }
            bine_func(EnsureDirectPreOpen());
            return true;
        }
        auto& bine_s = S();
        if (!bine_s.prelude || !bine_s.is_rendering) {
            return false;
        }
        bine_s.prelude->commands.emplace_back(std::forward<Func>(bine_func));
        return true;
    }

    /// Records `func(vk::CommandBuffer)` in order with other commands. The closure must own
    /// everything it uses (capture by value): it may run later on the recording thread.
    template <typename Func>
    void Record(Func&& bine_func) {
        ProducerScope bine_producer{*this, "Record"};
        if (S().secondary) [[unlikely]] {
            // BB_VK_GAME_SECONDARIES: the certified pass is recorded into a secondary command
            // buffer; its commands run at execution time, in order with the primary's. Once a
            // command refused the capture, nothing more may go into the dead buffer (a
            // RENDER_PASS_CONTINUE secondary takes no dispatch, copy or barrier: 10672).
            if (S().secondary_abort) [[unlikely]] {
                return;
            }
            bine_func(S().secondary_cmdbuf);
            return;
        }
        if (direct_submit_mode && tls_stream == nullptr) {
            if (S().prelude_capture && direct_prelude_open) [[unlikely]] {
                bine_func(EnsureDirectPreOpen());
                return;
            }
            ++S().record_serial;
            ++direct_records_in_batch;
            if (!current_cmdbuf) [[unlikely]] {
                EnsureDirectMainOpen();
            }
            bine_func(current_cmdbuf);
            return;
        }
        if (S().prelude_capture && S().prelude) [[unlikely]] {
            S().prelude->commands.emplace_back(std::forward<Func>(bine_func));
            return;
        }
        ++S().record_serial;
        // direct_mode is the sequencer's: a pass worker's commands always go to its own
        // stream's chunks (thread-local tls_stream), never into the sequencer's direct command
        // buffer, which may be recording at the same time.
        if ((tls_stream != nullptr || tls_pass_worker) && direct_mode) {
            // A stream normally avoids this branch; after SealStream (a submission from inside a
            // pass) the worker has no stream of its own left to defer to.
            ReportDirectRecording(tls_stream != nullptr ? "Record" : "Record after SealStream");
        }
        if (tls_stream == nullptr && (workers.empty() || direct_mode)) {
            bine_func(current_cmdbuf);
            return;
        }
        if (tls_stream == nullptr && BbToggle::Disabled(BbToggle::ThreadedRecording)) {
            EnterDirectMode();
            bine_func(current_cmdbuf);
            return;
        }
        if (!CurrentChunk().Push(std::forward<Func>(bine_func))) {
            RetireChunk();
            const bool bine_pushed = CurrentChunk().Push(std::forward<Func>(bine_func));
            ASSERT(bine_pushed);
        }
    }

    /// Record() for a draw, dispatch or pass that runs shaders, between GPU breadcrumbs
    /// (vk_breadcrumbs.h): on a GPU hang they say which one never finished.
    template <typename Func>
    void RecordCrumb(const Breadcrumbs::Crumb& bine_crumb, Func&& bine_func) {
        // A crumb's Note names a mark the submission must carry; a discarded secondary never
        // writes it, and the next submission would wait for a command that is not there.
        if (!Breadcrumbs::Enabled() || S().secondary) {
            Record(std::forward<Func>(bine_func));
            return;
        }
        const u32 bine_id = Breadcrumbs::Note(crumb_stream, bine_crumb);
        Record([bine_func = std::forward<Func>(bine_func), bine_stream = crumb_stream,
                bine_id](vk::CommandBuffer bine_cmdbuf) mutable {
            Breadcrumbs::Mark(bine_cmdbuf, bine_stream, bine_id, false);
            bine_func(bine_cmdbuf);
            Breadcrumbs::Mark(bine_cmdbuf, bine_stream, bine_id, true);
        });
    }

    /// Record() for one of our own commands (a copy, a clear, a barrier batch, an internal
    /// dispatch): between breadcrumbs naming it when BB_INTERNAL_CRUMBS=1, so a hang between
    /// two draw crumbs lands on the command it is stuck in (vk_breadcrumbs.h).
    /// `bine_bytes`: the transfer's size; `bine_groups`: an internal dispatch's group count.
    template <typename Func>
    void RecordInternal(const char* bine_name, u64 bine_bytes, u32 bine_groups, Func&& bine_func) {
        if (!Breadcrumbs::InternalCrumbsEnabled()) {
            Record(std::forward<Func>(bine_func));
            return;
        }
        Breadcrumbs::Crumb crumb{.kind = Breadcrumbs::Kind::Internal, .name = bine_name,
                                 .bytes = bine_bytes};
        crumb.count[0] = bine_groups;
        RecordCrumb(crumb, std::forward<Func>(bine_func));
    }
    template <typename Func>
    void RecordInternal(const char* bine_name, u64 bine_bytes, Func&& bine_func) {
        RecordInternal(bine_name, bine_bytes, 0, std::forward<Func>(bine_func));
    }

    /// The end of a command stream, and so of a segment of the submission about to be sent:
    /// with BB_INTERNAL_CRUMBS=1 a hang at a submission boundary names the boundary instead of
    /// the last draw of the segment. Called on the thread that ends the command buffer.
    void NoteStreamEnd(vk::CommandBuffer bine_cmdbuf);
    /// The id for such a crumb, noted by the caller (the producer) so that the ids keep the
    /// recording order of the commands; 0 when BB_INTERNAL_CRUMBS is off. A deferred end
    /// (Record's closure) must take the id here and only write the two marks where it ends.
    u32 NoteStreamEndId();

    /// Waits until the submission signalling `tick` is in the queue. Another thread's
    /// submission waiting for the tick on the same queue must not go first (BB_ASYNC_SUBMIT
    /// submits from the recording threads): the queue would wait for a later submission.
    /// BB_TICK_WAIT_WATCHDOG: in a wait that does not end, prints the ticks every 5 s.
    void WaitSubmitted(u64 bine_tick);

    /// WaitSubmitted for a thread that must not submit itself: its Record would go into the
    /// sequencer's chunk while stage B records into it (reserved for the recording side). Waits
    /// only for the producer's submission, without a timeout: a timeout would let the caller's
    /// write land under the queued reads (BB_V2_READY_TRAP_TABLES). `watchdog` runs every
    /// `interval` while the tick is still not handed to the queue: diagnostics only, the wait
    /// goes on.
    template <typename Watchdog>
    void WaitSubmittedNoSubmit(u64 bine_tick, std::chrono::milliseconds bine_interval,
                               Watchdog&& bine_watchdog) {
        if (submitted_tick.load(std::memory_order_acquire) >= bine_tick) {
            return;
        }
        auto bine_next_report = std::chrono::steady_clock::now() + bine_interval;
        std::unique_lock bine_lk{submitted_cv_mutex};
        SubmittedCvWaitScope bine_waiter{*this};
        while (submitted_tick.load(std::memory_order_seq_cst) < bine_tick) {
            if (submitted_cv.wait_for(bine_lk, bine_interval) != std::cv_status::timeout) {
                continue;
            }
            if (submitted_tick.load(std::memory_order_acquire) >= bine_tick) {
                return;
            }
            if (const auto bine_now = std::chrono::steady_clock::now();
                bine_now >= bine_next_report) {
                bine_next_report = bine_now + bine_interval;
                bine_watchdog();
            }
        }
    }

    /// The submission signalling `tick` is in the queue already (no wait).
    [[nodiscard]] u64 SubmittedTick() const noexcept {
        return submitted_tick.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool IsSubmitted(u64 bine_tick) const noexcept {
        return submitted_tick.load(std::memory_order_acquire) >= bine_tick;
    }

    /// The breadcrumb stream of this scheduler, for passes recorded on CommandBuffer().
    [[nodiscard]] u32 CrumbStream() const noexcept {
        return crumb_stream;
    }

    /// True when Record() defers commands (and RecordData() copies into chunks).
    [[nodiscard]] bool IsRecordingDeferred() const noexcept {
        if (S().secondary) [[unlikely]] {
            return false; // recorded now, into the secondary command buffer
        }
        // A pass worker's stream always records into its own chunks; direct_mode belongs to the
        // sequencer and must not shorten the lifetime of the worker's recorded data.
        if (tls_stream != nullptr) {
            return true;
        }
        return !workers.empty() && !direct_mode &&
               !BbToggle::Disabled(BbToggle::ThreadedRecording);
    }

    [[nodiscard]] const Instance& GetInstance() const noexcept {
        return instance;
    }
    [[nodiscard]] u64 CommandBufferEpoch() const noexcept {
        return S().command_buffer_epoch;
    }
    [[nodiscard]] u64 RecordSerial() const noexcept {
        return S().record_serial;
    }
    [[nodiscard]] u64 PassEpoch() const noexcept {
        return S().pass_epoch;
    }
    [[nodiscard]] u64 ChunkEpoch() const noexcept {
        return chunk_epoch.load(std::memory_order_relaxed);
    }
    void InvalidatePassDedup() noexcept {
        ++S().pass_epoch;
        BumpChunkEpoch();
    }
    void InvalidateCommandDedup() noexcept {
        ++S().command_buffer_epoch;
        ++S().pass_epoch;
        BumpChunkEpoch();
    }
    /// The chunk epoch is read by every drawing thread's multi-draw memo: atomic, monotonic.
    void BumpChunkEpoch() noexcept {
        chunk_epoch.fetch_add(1, std::memory_order_relaxed);
    }
    [[nodiscard]] const void* LastRecordedCommand() const noexcept {
        return S().record_chunk ? S().record_chunk->LastCommand() : nullptr;
    }
    void* TryAllocateCurrentChunk(size_t bine_bytes, size_t bine_align) {
        ProducerScope bine_producer{*this, "TryAllocateCurrentChunk"};
        if (!IsRecordingDeferred()) {
            return nullptr;
        }
        return CurrentChunk().Allocate(bine_bytes, bine_align);
    }
    void* AllocateChunkBytes(size_t bine_bytes, size_t bine_align, size_t bine_reserveAfter = 128) {
        ProducerScope bine_producer{*this, "AllocateChunkBytes"};
        if (!IsRecordingDeferred()) {
            return nullptr;
        }
        ReserveRecordData(bine_bytes + bine_align + bine_reserveAfter);
        return CurrentChunk().Allocate(bine_bytes, bine_align);
    }
    MultiDrawState& GetMultiDrawState();

    /// Bytes recorded into the current chunk (BB_DRAW_SPLIT=verify: did preparation record?).
    /// Producer thread only.
    [[nodiscard]] size_t CurrentRecordBytes() const noexcept {
        if (S().secondary) [[unlikely]] {
            return 0;
        }
        return S().record_chunk ? S().record_chunk->Size() : 0;
    }

    /// Makes room for `bytes` of RecordData() plus the command that uses them in the current
    /// chunk: data and command must share a chunk, which is recycled once executed.
    void ReserveRecordData(size_t bine_bytes) {
        if (!IsRecordingDeferred()) {
            return;
        }
        ASSERT(bine_bytes + 1024 <= RecordChunk::Capacity);
        if (RecordChunk::Capacity - CurrentChunk().Size() < bine_bytes + 1024) {
            RetireChunk();
        }
    }

    /// Copies `data` into recording storage that lives until the command that uses it has
    /// been recorded (the same chunk). With threaded recording off, returns `data` itself.
    template <typename T>
    std::span<const T> RecordData(std::span<const T> bine_data) {
        ProducerScope bine_producer{*this, "RecordData"};
        if (!IsRecordingDeferred() || bine_data.empty()) {
            return bine_data;
        }
        // Room for the data and the command that follows it, so both stay in one chunk.
        const size_t bine_bytes = bine_data.size_bytes();
        ReserveRecordData(bine_bytes + alignof(T));
        auto* bine_dst = static_cast<T*>(CurrentChunk().Allocate(bine_bytes, alignof(T)));
        std::memcpy(bine_dst, bine_data.data(), bine_bytes);
        return {bine_dst, bine_data.size()};
    }

    /// Hands recorded commands to the recording threads. Called at points where no caller holds
    /// the raw command buffer; small batches are kept. Without `force` (the end of a draw or
    /// dispatch: nothing but the dynamic state and the render pass carries over to the next
    /// command) a long enough segment is cut there, and the next one goes to another thread.
    void KickRecording(bool bine_force = false);

    /// Work that may not span command buffers or render pass instances (an occlusion
    /// query, vk_occlusion.h). While one is set, Suspend is called before every boundary (a
    /// render pass beginning or ending, a segment cut, a direct segment, a submission) and Resume
    /// right after it; `inside_render_pass` tells where the commands they record go. Called on
    /// the recording side, as Record.
    struct CarriedScope {
        virtual void Suspend(bool bine_insideRenderPass) = 0;
        virtual void Resume(bool bine_insideRenderPass) = 0;
        /// Whether the scope holds commands now. A scope may stay bound for the stream's life
        /// (the occlusion queries set theirs once) and only matter while a segment is open; a
        /// secondary capture is refused only by an active one.
        [[nodiscard]] virtual bool QueryActive() {
            return true;
        }
    protected:
        ~CarriedScope() = default;
    };
    void SetCarriedScope(CarriedScope* bine_scope) {
        S().carried_scope = bine_scope;
    }
    /// Waits until every recorded command is in the command buffer.
    void SyncRecording();

    /// Guest memory copies on the recording thread (small ones, RecordHostCopy) or the
    /// copy threads (BbCopy::Async) must be done before the guest learns the GPU is past them
    /// (it may then rewrite the memory, e.g. UI vertices: flickering) and before the
    /// submission that reads them. Waits for all.
    void WaitHostCopies();

    /// Guest memory [address, address + size) a host copy issued now will read (the
    /// source of a deferred upload or rename). WaitHostCopiesFor waits only for these.
    void NoteHostCopySource(u64 bine_address, u64 bine_size);
    /// Waits for the host copies when one of them may still read [address, address + size): a
    /// write there (the command processor's WRITE_DATA/DMA) must not change what they copy.
    /// Writes elsewhere do not wait (the hardware's command processor writes do not wait for
    /// earlier draws either).
    void WaitHostCopiesFor(u64 bine_address, u64 bine_size);

    /// Runs `copy` on a recording thread in order with the commands and the other host copies
    /// (the threads spin for work anyway, so small copies cost no wakeup);
    /// WaitHostCopies() covers it.
    template <typename Func>
    void RecordHostCopy(Func&& bine_copy) {
        // Pass workers issue these in parallel: the sequence is taken atomically and completion
        // is counted, not maxed by sequence (copies on different streams finish out of order).
        host_copies_issued.fetch_add(1, std::memory_order_relaxed);
        RecordOrdered([bine_copy = std::forward<Func>(bine_copy), this] {
            bine_copy();
            host_copies_done.fetch_add(1, std::memory_order_release);
        });
    }

    /// Whether a render pass with exactly this state is open.
    /// A render pass instance is open in the command stream.
    [[nodiscard]] bool IsRendering() const noexcept {
        return S().is_rendering;
    }

    [[nodiscard]] static bool KeepUnusedColorPassEnabled() noexcept;
    [[nodiscard]] bool CanKeepOpenColorPassForDepthOnly(const RenderState& bine_state) const noexcept;
    [[nodiscard]] bool HasOpenWritableColorPassWithDepth(vk::ImageView bine_depthView) const noexcept;

    /// Whether the open pass is the one `bine_state` names: the consumed clears (the game's
    /// registers still request them) do not make it another pass.
    [[nodiscard]] bool IsRenderingWith(const RenderState& bine_state) const {
        return S().is_rendering &&
               (SameOpenState(S().render_state, bine_state) ||
                (!S().next_pass_secondary && CanKeepOpenColorPassForDepthOnly(bine_state)));
    }

    /// Whether the open pass was begun for secondary command buffers only: without
    /// VK_KHR_maintenance7 an inline draw (or a copy/barrier) may not enter it.
    [[nodiscard]] bool PassIsSecondaryContents() const noexcept {
        return S().is_rendering && S().pass_secondary_contents;
    }

    [[nodiscard]] bool PassIsInlineContents() const noexcept {
        return S().is_rendering && S().pass_inline_contents;
    }

    /// Whether the passes this scheduler opens carry both CONTENTS bits (VK_KHR_maintenance7
    /// mixed passes): a secondary recorded for them must inherit CONTENTS_INLINE, since the
    /// flags of its VkCommandBufferInheritanceRenderingInfo must equal the primary's without
    /// CONTENTS_SECONDARY (VUID-vkCmdExecuteCommands-flags-06026). Session constant.
    [[nodiscard]] bool MixedPasses() const noexcept;

    /// BB_SCHED_CLEAR_NORM: the clear flags of an open pass's stored state are zeroed once the
    /// pass began (a later identical attachment state with clears must match the open one).
    [[nodiscard]] static bool ClearNormEnabled() noexcept;

    /// The state as an open pass stores it: with BB_SCHED_CLEAR_NORM the clears were consumed by
    /// the begin, so they are dropped. The caller's state (built from the still-set clear bits in
    /// DB_RENDER_CONTROL) must be put through the same function before it is compared.
    [[nodiscard]] static RenderState OpenState(const RenderState& bine_state) noexcept {
        if (!ClearNormEnabled()) {
            return bine_state;
        }
        RenderState norm = bine_state;
        NormalizeOpenRenderState(norm);
        return norm;
    }

    /// Whether the open (or suspended) instance `bine_open` describes the pass `bine_state` asks
    /// for: only the clear bits and values may differ, they were consumed when it began. The
    /// copy is made only when the states differ as they are: most comparisons are of an already
    /// normalized state and stay one memcmp.
    [[nodiscard]] static bool SameOpenState(const RenderState& bine_open,
                                            const RenderState& bine_state) noexcept {
        if (bine_open == bine_state) {
            return true;
        }
        return ClearNormEnabled() && bine_open == OpenState(bine_state);
    }

    /// Closes any open secondary-only pass (keeping its attachments resumable with eLoad) and
    /// clears a suspended secondary-contents bit (e.g., after MaybeSplit) so an inline draw never
    /// resumes or enters a pass carrying VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT.
    /// With VK_KHR_maintenance7 (BB_GAME_VK_DIRECT_MIXED_PASS) a pass opened with both bits
    /// accepts inline draws and executeCommands, so nothing is closed.
    void PrepareInlinePass() {
        if (S().is_rendering) {
            if (S().pass_secondary_contents && !S().pass_inline_contents) {
                const RenderState open_state = S().render_state;
                EndRendering();
                ResumeRendering(open_state);
            }
            return;
        }
        S().pass_secondary_contents = false;
        S().pass_inline_contents = false;
    }

    /// Whether `EndRendering()` / a secondary left `state` suspended to resume with eLoad.
    [[nodiscard]] bool IsResumingWith(const RenderState& bine_state) const noexcept {
        return !S().is_rendering && S().resume_rendering &&
               SameOpenState(S().render_state, bine_state);
    }

    /// Whether BeginRendering(state) would start a new render pass. Its consumed clears (still
    /// set in `bine_state`) name the open pass.
    [[nodiscard]] bool WillBeginRendering(const RenderState& bine_state) const {
        return !IsRenderingWith(bine_state);
    }

    /// BB_PASS_MT: a cut was deferred to the next pass boundary.
    [[nodiscard]] bool PendingPassCut() const noexcept { return S().pass_split_pending; }

    /// BB_PASS_MT: makes the deferred cut now. The caller must have closed the pass first: the
    /// draw path cuts before the new pass's dynamic state is recorded (BeginRendering alone is
    /// too late: it records that state before it begins the pass).
    void CutPendingSegmentBeforePass();

    /// CommandBuffer() calls that waited for a recording thread (BB_FRAME_STATS).
    static inline std::atomic<u64> direct_recordings{0};
    /// Command buffer segments submitted (BB_FRAME_STATS: segments per submission).
    static inline std::atomic<u64> recorded_segments{0};
    static inline std::atomic<u64> recorded_submissions{0};

    /// The tick the commands recorded now will signal.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return work_semaphore.CurrentTick();
    }

    /// Whether the GPU has finished `tick` (asks the driver when the last answer was no).
    /// BB_GPU_PROFILE: the next submission ends a frame (the gap after it holds the presenter's
    /// own submission).
    void NoteFrameEndSubmission() noexcept {
        frame_end_submission = true;
    }

    [[nodiscard]] bool IsFree(u64 bine_tick) noexcept {
        if (work_semaphore.IsFree(bine_tick)) {
            return true;
        }
        work_semaphore.Refresh();
        return work_semaphore.IsFree(bine_tick);
    }

    /// The timeline semaphore the submissions signal.
    [[nodiscard]] Semaphore* GetWorkSemaphore() noexcept {
        return std::addressof(work_semaphore);
    }

    /// BB_VK_GAME_SECONDARIES: the next render pass opened on this stream declares that its
    /// contents are secondary command buffers (VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT).
    /// Without VK_KHR_maintenance7 such an instance may hold nothing but executeCommands, so this
    /// is set only for the pass created around a secondary (Scheduler::ReopenForSecondaries).
    void SetNextPassSecondaryContents(bool bine_on) noexcept {
        S().next_pass_secondary = bine_on;
    }

    /// Starts recording this stream's commands into a secondary command buffer. The primary must
    /// have the same render pass open already; the dynamic state is invalidated because a
    /// secondary does not inherit it. Returns false (nothing changed) when a prelude is open (a
    /// prelude command recorded into the secondary would run in the wrong place), when the
    /// stream already is in a secondary, or when a stream's segment is open (a pass worker).
    bool BeginSecondary(vk::CommandBuffer bine_cmdbuf);

    /// Ends the secondary capture. `bine_primaryState` is the render pass the primary has open:
    /// a failed capture may have closed it in the tracker, so it is put back. The dynamic state
    /// is invalidated either way (the secondary's commands do not describe the primary's state).
    /// Returns whether nothing illegal was recorded (no pass begin/end, submission, ordered
    /// task, chunk hand-over or write).
    [[nodiscard]] bool EndSecondary(const RenderState& bine_primaryState);

    [[nodiscard]] bool InSecondary() const noexcept {
        return S().secondary;
    }

    /// BB_VK_GAME_SECONDARIES: the open capture was refused and will be discarded; the caller
    /// stops recording and replays the pass inline.
    [[nodiscard]] bool SecondaryAborted() const noexcept {
        return S().secondary && S().secondary_abort;
    }

    /// An occlusion segment (or another carried scope) is bound to this stream and active: its
    /// query commands cannot be moved into a secondary-contents pass instance.
    [[nodiscard]] bool HasCarriedScope() const noexcept {
        return S().carried_scope != nullptr && S().carried_scope->QueryActive();
    }

    /// BB_VK_GAME_SECONDARIES: a command that a RENDER_PASS_CONTINUE secondary cannot hold (a copy,
    /// a barrier, a raw command buffer) refuses the capture. The recording is abandoned before the
    /// command's own host state (pending barriers, accesses) is consumed, so the inline replay of
    /// the pass does the whole work again.
    void RefuseSecondary(VkGameSecondaries::AbortReason bine_reason) noexcept {
        if (!S().secondary) {
            return;
        }
        VkGameSecondaries::NoteAbort(bine_reason);
        S().secondary_abort = true;
    }

    /// BB_VK_GAME_SECONDARIES: the open pass's tail was recorded into `bine_secondary`. Vulkan 1.3
    /// without VK_KHR_maintenance7 forbids mixing inline draws and executeCommands in one
    /// rendering instance, so the pass that held only the opening inline draw is closed, the same
    /// state is re-begun with the secondary-contents bit and eLoad (no clear), the secondary is
    /// executed inside it, and it is closed again. The next draw of the same state resumes the
    /// logical pass without clearing it.
    void ReopenForSecondaries(vk::CommandBuffer bine_secondary);

    /// BB_GAME_VK_DIRECT: opens a fresh pass of `state` whose only content is the game thread's
    /// pre-recorded secondary, then closes it. The point is that the pass declares
    /// VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT: without VK_KHR_maintenance7 an
    /// instance begun with it may hold nothing but executeCommands, and the caller's pass was
    /// closed for the compute dispatch anyway. `bine_resumePass`: the primary had this exact
    /// pass open and it was just closed, so the attachments already hold its content (eLoad);
    /// otherwise the state's clear ops run as a fresh instance.
    void ExecutePreRecordedSecondary(const RenderState& bine_state, vk::CommandBuffer bine_secondary,
                                     bool bine_resumePass = false);

    /// BB_GAME_VK_DIRECT batching: the same pass instance, but its content is several pre-recorded
    /// secondaries executed in recording order. One BeginRendering -> executeCommands -> EndRendering
    /// for the whole run, so consecutive spans of one pass do not open a pass each.
    void ExecutePreRecordedSecondaries(const RenderState& bine_state,
                                       std::span<const vk::CommandBuffer> bine_secondaries,
                                       bool bine_resumePass = false);

    /// BB_GAME_VK_DIRECT_PREDISPATCH: appends `bine_secondaries` to the pass that is already open
    /// for secondary contents. The caller dispatched their prep rows before this call; an open
    /// contents-secondary pass accepts executeCommands and nothing else.
    void ExecutePreRecordedInOpenPass(std::span<const vk::CommandBuffer> bine_secondaries);

    /// BB_GAME_VK_DIRECT_PREDISPATCH: executes `bine_secondaries` in `bine_state`, reusing the
    /// open secondary-contents instance when it already describes that state, and leaves the pass
    /// open for the next run. The caller has dispatched the prep rows and closed any other pass.
    void ExecutePreRecordedSecondariesKeepOpen(const RenderState& bine_state,
                                               std::span<const vk::CommandBuffer> bine_secondaries,
                                               bool bine_resumePass = false);

    /// BB_GAME_VK_DIRECT: a span that belonged to the open pass was refused after the pass was
    /// closed for V2Ready::PreparePass. The inline replay that follows re-begins the same state;
    /// the attachments already hold the pass's content, so it must load, not clear.
    void ResumeRendering(const RenderState& bine_state) noexcept {
        if (!S().is_rendering && SameOpenState(S().render_state, bine_state)) {
            S().resume_rendering = true;
        }
    }

    /// Runs `func` once the GPU has finished the current tick: at a later submission or
    /// PopPendingOperations, on the recording side.
    void DeferOperation(Common::UniqueFunction<void>&& bine_func) {
        std::scoped_lock bine_lk{pending_ops_mutex};
        pending_ops.push_back({std::move(bine_func), CurrentTick()});
        num_pending_ops.fetch_add(1, std::memory_order_release);
    }

    /// Runs `func` as soon as the GPU has finished the current tick, on a thread of its own.
    void DeferPriorityOperation(Common::UniqueFunction<void>&& bine_func) {
        {
            std::scoped_lock bine_lk{priority_ops_mutex};
            priority_ops.push_back({std::move(bine_func), CurrentTick()});
        }
        priority_ops_cv.notify_one();
    }

    /// Runs `func(submit_tick)` once the submission that carries the commands recorded before this
    /// call is handed to the queue. `submit_tick` is the timeline value that submission signals, so
    /// a resource released at that tick is never reused while the GPU still reads it: unlike
    /// `CurrentTick()` at recording time, a submission posted in between cannot make the value
    /// name an earlier submission. The callback runs on the submitting thread; it must not record
    /// commands. A callback whose batch was already submitted runs at the next submission with a
    /// later tick, which is why the caller may capture a weak owner.
    void DeferToSubmission(Common::UniqueFunction<void, u64>&& bine_func);

    /// Appends pre-recorded external primary command buffers (`WorkerCommandStream`) in exact
    /// stream order within the current submission without extra `vkQueueSubmit2` under
    /// `BB_VK_DIRECT_SUBMIT=1`, or cleanly seals/submits them via the legacy path when `=0`.
    void SubmitExternalPrimaryCommandBuffers(std::span<const vk::CommandBuffer> bine_cbs);

    /// Attaches a cleanup callback to the current `DirectSubmitBatch` (invoked after GPU completes
    /// its `timeline_tick`), falling back to `DeferOperation` when `BB_VK_DIRECT_SUBMIT=0`.
    void DeferBatchCleanup(std::function<void()> bine_cleanup);

    /// Optional `SubmitCoalescer` watermark target updated by `bb:VkSubmit` on retirement.
    void SetSubmitCoalescer(SubmitCoalescer* bine_coalescer) noexcept {
        submit_coalescer = bine_coalescer;
    }

    [[nodiscard]] bool IsDirectSubmitEnabled() const noexcept {
        return direct_submit_mode;
    }
    [[nodiscard]] bool InDirectSegment() const noexcept {
        return direct_segment;
    }
    [[nodiscard]] bool InDirectMode() const noexcept {
        return direct_mode;
    }
    [[nodiscard]] static bool AvoidDirectSyncEnabled() noexcept {
        static const bool on = !bb_env_off("BB_SCHED_AVOID_DIRECT_SYNC");
        return on;
    }

    /// Held around every queue submission and present (the queue is shared). Records its owner
    /// for the GPU watchdog; the queue calls themselves take QueueMutex (submit_mutex.h).
    static SubmitMutex submit_mutex;

    /// Diagnostics (GPU watchdog): what the ordered submissions wait for — the running task's
    /// stage (host copies, submit_mutex, vkQueueSubmit2, after-submit), or the oldest queued
    /// chunk and how far the recording it waits for has come.
    std::string DescribeOrdered();

private:
    static constexpr u32 MaxSegments = SubmissionBatch::MaxSegments;

    /// A recording thread. It owns a command pool (worker 0: the scheduler's) and records the
    /// segments i with i % workers.size() == its index.
    struct Worker {
        CommandPool* pool{};
        std::unique_ptr<CommandPool> own_pool;
        std::deque<std::unique_ptr<RecordChunk>> queue; ///< guarded by recorder_mutex
        std::atomic<size_t> queued{0};                  ///< queue.size() for lock-free polling
        bool busy = false;     ///< running a chunk (guarded by recorder_mutex)
        bool sleeping = false; ///< waiting on cv (guarded by recorder_mutex)
        std::condition_variable_any cv;
        std::jthread thread;
    };

    void AllocateWorkerCommandBuffers();
    SubmissionBatch* AcquireBatch();
    /// BB_ASYNC_SUBMIT: hands the submission to the recording threads (it goes out once its
    /// segments are recorded) instead of waiting for them here. Returns the tick it signals.
    u64 SubmitAsync(SubmitInfo& bine_info);
    void InitDirectSubmitPool();
    void ShutdownDirectSubmitPool();
    vk::CommandBuffer EnsureDirectPreOpen();
    vk::CommandBuffer EnsureDirectMainOpen();
    void EmitDirectPreBarrierAndEnd(vk::CommandBuffer bine_pre);
    u64 SubmitDirect(SubmitInfo& bine_info);
    void QueueSubmitBatch(std::span<DirectSubmitBatch* const> bine_batches);

    /// Runs the DeferToSubmission callbacks whose batch is covered by `bine_batch_seq`.
    void RunSubmissionDeferred(u64 bine_batch_seq, u64 bine_tick);
    void RunSubmissionDeferredBatch(std::span<DirectSubmitBatch* const> bine_batches);

    std::unique_ptr<RecordChunk> AcquireChunk();

    /// Moves the full current chunk aside; a new one takes its place (swapped in: never null).
    void RetireChunk() {
        ProducerScope bine_producer{*this, "RetireChunk"};
        BumpChunkEpoch();
        auto bine_full = AcquireChunk();
        S().record_chunk.swap(bine_full);
        if (bine_full) {
            S().segment_bytes += bine_full->Size();
            S().full_chunks.push_back(std::move(bine_full));
        }
    }

    /// The current chunks, never null: replacements are swapped in, so a fault handler that
    /// records on this thread while one is replaced still finds one; a null one (a build without
    /// that, issue #100: a read of RecordChunk::Capacity at address 0x20000) is replaced here.
    RecordChunk& CurrentChunk() {
        if (!S().record_chunk) [[unlikely]] {
            S().record_chunk = AcquireChunk();
        }
        return *S().record_chunk;
    }
    RecordChunk& OrderedChunk() {
        if (!S().ordered_chunk) [[unlikely]] {
            S().ordered_chunk = AcquireChunk();
        }
        return *S().ordered_chunk;
    }

    /// Waits for the recording threads, then records on this thread into the current segment's
    /// command buffer until the next KickRecording(). With BB_ASYNC_SUBMIT, into a
    /// segment of its own instead, without waiting (direct_segment).
    bool EnterDirectMode();

    /// Ends the direct segment (this thread's command buffer); the next commands go to a new
    /// segment of the recording threads.
    void LeaveDirectSegment();

    /// Whether ordered tasks run on the calling thread right away: no recording threads, or
    /// direct mode after waiting for them (not a direct segment: earlier tasks may be queued).
    [[nodiscard]] bool OrderedInline() const noexcept {
        // A pass worker's commands are deferred in its own chunks and direct_mode belongs to the
        // sequencer: its ordered tasks go through the ordered chunks (after those commands).
        if (tls_stream != nullptr) {
            return false;
        }
        return workers.empty() || (direct_mode && !direct_segment);
    }

    /// Cuts the command stream after the current segment when it is long enough.
    void MaybeSplit();

    /// BB_PASS_MT: cuts the stream between render passes (MaybeSplit defers to it inside a pass).
    void CutSegment();

    /// Hands the current segment's chunks and the ordered chunks to the recording threads.
    void HandOver();

    /// Runs `func()` on a recording thread, in order with the other ordered tasks (guest memory
    /// copies and the fence signals after them) and after every command recorded before it, in
    /// all segments: the guest sees its fences no earlier than in 0.2. Fences signalled ahead of
    /// the queued recording coincided with frequent guest heap corruption (guest offset
    /// 0x263b8e7: 3 of 4 soak runs instead of none).
    template <typename Func>
    void RecordOrdered(Func&& bine_func) {
        ProducerScope bine_producer{*this, "RecordOrdered"};
        if (S().secondary) [[unlikely]] {
            VkGameSecondaries::NoteAbort(VkGameSecondaries::AbortReason::Ordered);
            S().secondary_abort = true; // ordered tasks (copies, fences) run on the inline replay
            return;
        }
        if (tls_stream != nullptr) {
            ReportInStream("RecordOrdered");
        }
        if (OrderedInline()) {
            bine_func();
            return;
        }
        if (BbToggle::Disabled(BbToggle::ThreadedRecording)) {
            EnterDirectMode();
            bine_func();
            return;
        }
        auto bine_command = [bine_func = std::forward<Func>(bine_func)](vk::CommandBuffer) mutable { bine_func(); };
        RecordChunk& bine_chunk = OrderedChunk();
        if (bine_chunk.Empty() && WatchdogDiagEnabled()) {
            // Diagnostics (DescribeOrdered): the recording tick this chunk was queued at.
            bine_chunk.diag_tick = CurrentTick();
            bine_chunk.diag_since_ns = NowNs();
        }
        if (!bine_chunk.Push(std::move(bine_command))) {
            auto bine_full = AcquireChunk();
            S().ordered_chunk.swap(bine_full);
            S().ordered_full.push_back(std::move(bine_full));
            RecordChunk& bine_next = OrderedChunk();
            if (WatchdogDiagEnabled()) {
                bine_next.diag_tick = CurrentTick();
                bine_next.diag_since_ns = NowNs();
            }
            const bool bine_pushed = bine_next.Push(std::move(bine_command));
            ASSERT(bine_pushed);
        }
    }

    [[nodiscard]] bool RecordingIdle() const; ///< with recorder_mutex held

    /// Whether the oldest ordered chunk may run: the commands handed over before it are
    /// recorded (with recorder_mutex held).
    [[nodiscard]] bool OrderedReady() const;
    [[nodiscard]] std::deque<std::unique_ptr<RecordChunk>>::const_iterator NextOrdered() const;

    void RecorderThread(std::stop_token bine_stoken, u32 bine_index);

    /// Submits the recorded commands; both return the tick the submission signals.
    u64 SubmitExecution(SubmitInfo& bine_info);
    u64 SubmitExecutionLocked(SubmitInfo& bine_info);

    void PriorityOpsThread(std::stop_token bine_stop);
    /// Submits `cmdbufs` with `info`'s waits and signals (submit_mutex held).
    void QueueSubmit(std::span<const vk::CommandBuffer> bine_cmdbufs, SubmitInfo& bine_info);

private:
    const Instance& instance;
    /// BB_SUBMIT_ORDER: one producer at a time from its tick to its ordered submission.
    SubmitOrderGate submit_order;
    u32 crumb_stream = 0; ///< GPU breadcrumbs (vk_breadcrumbs.h)
    Semaphore work_semaphore;
    CommandPool command_pool;
    SubmitFunc on_submit{};
    bool renders_frames = false;
    vk::CommandBuffer current_cmdbuf;
    struct PendingOp {
        Common::UniqueFunction<void> callback;
        u64 gpu_tick;
    };
    /// Operations may defer more operations while they run: a recursive mutex.
    std::deque<PendingOp> pending_ops;
    std::recursive_mutex pending_ops_mutex;
    u32 pending_polls = 0;
    std::atomic<u32> num_pending_ops{0}; ///< pending_ops.size(), checked without the lock
    std::deque<PendingOp> priority_ops;
    std::mutex priority_ops_mutex;
    std::condition_variable_any priority_ops_cv;
    std::jthread priority_ops_thread;
    /// BB_V2_PASS_IMAGE_FAST: bumps when a pass opens or closes (RenderPassSerial).
    std::atomic<u64> render_pass_serial{0};
    // Threaded recording. Commands go into chunks of the current segment; segments are
    // recorded in parallel, each into its own command buffer, and a submission runs their
    // command buffers in order. Guest memory copies and fence signals go into ordered chunks,
    // which one recording thread at a time runs in order, each once the commands handed over
    // before it are recorded.
    std::vector<std::unique_ptr<Worker>> workers; ///< empty: recording on the calling thread
    /// The current submission's segments and the chunks of each handed to the recording threads
    /// and recorded (guarded by recorder_mutex); with BB_ASYNC_SUBMIT earlier ones may still be
    /// in flight (free_batches: those submitted).
    SubmissionBatch* batch = nullptr;
    std::vector<std::unique_ptr<SubmissionBatch>> all_batches;
    std::vector<SubmissionBatch*> free_batches; ///< guarded by recorder_mutex
    /// The submission batch commands are recorded into now (its `seq`), read by
    /// DeferToSubmission after the commands: a callback then runs at that submission's tick or a
    /// later one, never earlier.
    std::atomic<u64> current_batch_seq{0};
    struct DeferredSubmission {
        u64 batch_seq = 0;
        Common::UniqueFunction<void, u64> func;
    };
    std::mutex submit_defer_mutex;
    std::vector<DeferredSubmission> submit_deferred;
    std::atomic<u32> num_submit_deferred{0};
    bool frame_end_submission = false;
    u32 submission_in_frame = 0; ///< BB_GPU_PROFILE: submissions since the frame's last one
    bool async_submit = false; ///< BB_ASYNC_SUBMIT (default on)
    bool direct_submit_mode = false; ///< BB_VK_DIRECT_SUBMIT (opt-in =1)
    bool direct_prelude_open = false;
    u64 direct_records_in_batch = 0;
    u64 next_direct_batch_seq = 1;
    DirectSubmitBatch* active_direct_batch = nullptr;
    std::unique_ptr<DirectSubmitPool> direct_submit_pool;
    std::array<SubmitInfo, kBatchPoolSize> direct_submit_infos{};
    SubmitCoalescer* submit_coalescer = nullptr;
    /// The last tick handed to the queue (WaitSubmitted) and the waiters of WaitSubmittedNoSubmit.
    /// Several producers post submissions in the order they took their ticks (BB_SUBMIT_ORDER);
    /// their ordered tasks still run one at a time, but the watermark only ever rises: a lower
    /// NoteSubmitted (a task ordered before one already noted) must not take WaitSubmitted back.
    struct SubmittedCvWaitScope {
        Scheduler& self;
        explicit SubmittedCvWaitScope(Scheduler& s) noexcept : self{s} {
            self.submitted_cv_waiters.fetch_add(1u, std::memory_order_seq_cst);
        }
        ~SubmittedCvWaitScope() noexcept {
            self.submitted_cv_waiters.fetch_sub(1u, std::memory_order_acq_rel);
        }
        SubmittedCvWaitScope(const SubmittedCvWaitScope&) = delete;
        SubmittedCvWaitScope& operator=(const SubmittedCvWaitScope&) = delete;
    };

    struct ActiveSubmitWaitScope {
        Scheduler& self;
        explicit ActiveSubmitWaitScope(Scheduler& s) noexcept : self{s} {
            self.active_submit_waiters.fetch_add(1u, std::memory_order_acq_rel);
        }
        ~ActiveSubmitWaitScope() noexcept {
            self.active_submit_waiters.fetch_sub(1u, std::memory_order_acq_rel);
        }
        ActiveSubmitWaitScope(const ActiveSubmitWaitScope&) = delete;
        ActiveSubmitWaitScope& operator=(const ActiveSubmitWaitScope&) = delete;
    };

    [[nodiscard]] bool HasUrgentSubmitWaiters() const noexcept {
        return active_submit_waiters.load(std::memory_order_acquire) != 0u ||
               submitted_cv_waiters.load(std::memory_order_acquire) != 0u;
    }

    void NoteSubmitted(u64 bine_tick) noexcept {
        if (!AdvanceSubmittedWatermark(submitted_tick, bine_tick, std::memory_order_seq_cst)) {
            return;
        }
        submitted_tick.notify_all();
        if (submitted_cv_waiters.load(std::memory_order_seq_cst) != 0u) [[unlikely]] {
            std::scoped_lock lk{submitted_cv_mutex};
            submitted_cv.notify_all();
        }
    }
    std::atomic<u64> submitted_tick{0};       ///< the last tick handed to the queue (WaitSubmitted)
    std::atomic<u32> active_submit_waiters{0}; ///< fast-path WaitSubmitted waiters (Present / signals)
    std::atomic<u32> submitted_cv_waiters{0}; ///< slow-path CV waiters (watchdog / trap)
    std::mutex submitted_cv_mutex;            ///< orders CV waits on the slow watchdog/trap path
    std::condition_variable submitted_cv;
    /// Diagnostics: the ordered submission running now (stage 1 host copies, 2 submit_mutex,
    /// 3 queue submit, 4 after-submit). 0: none; a queued task is described by its chunk.
    void NoteOrderedStage(u32 bine_stage, u64 bine_tick) noexcept;
    std::atomic<u32> ordered_stage{0};
    std::atomic<u64> ordered_tick{0};
    std::atomic<u32> ordered_tid{0};
    std::atomic<u64> ordered_stage_since_ns{0};
    u32 current_segment = 0;
    std::atomic<u32> active_worker{0}; ///< the worker of current_segment (it spins for work)
    size_t split_bytes = 0;            ///< segment length at which the stream is cut
    u64 next_batch_seq = 1; ///< recorder_mutex
    std::mutex recorder_mutex;
    std::condition_variable_any recorder_idle_cv;
    std::deque<std::unique_ptr<RecordChunk>> ordered_queue; ///< guarded by recorder_mutex
    std::atomic<size_t> ordered_queued{0};
    bool ordered_running = false; ///< a thread runs ordered chunks (guarded by recorder_mutex)
    std::vector<std::unique_ptr<RecordChunk>> free_chunks;
    bool direct_mode = false; ///< the command buffer is recorded on the caller's thread
    /// Direct_mode in a segment of its own (direct_pool), the recording threads going on
    /// with the segments before it.
    bool direct_segment = false;
    void CarrySuspend(bool bine_insideRenderPass) {
        if (S().carried_scope) {
            S().carried_scope->Suspend(bine_insideRenderPass);
        }
    }
    void CarryResume(bool bine_insideRenderPass) {
        if (S().carried_scope) {
            S().carried_scope->Resume(bine_insideRenderPass);
        }
    }
    std::unique_ptr<CommandPool> direct_pool; ///< used by the producer thread only
    std::atomic<u64> host_copies_issued{0}; ///< incremented by every recording thread
    std::atomic<u64> host_copies_done{0};   ///< completed copies (not their sequence: streams finish out of order)
    /// Host copy sources by 64 KiB granule in a direct-mapped table: a slot is pending while its
    /// note is newer than the last completed WaitHostCopies; a slot two granules share is a
    /// wildcard (any granule mapping there counts as pending).
    struct HostCopySlot {
        u64 granule = 0;
        u64 seq = 0;
    };
    static constexpr u32 HostCopySlots = 4096;
    static constexpr u64 HostCopyWildcard = ~u64(0);
    std::mutex host_copy_sources_mutex;
    std::array<HostCopySlot, HostCopySlots> host_copy_slots{};
    u64 host_copy_source_seq = 0;
    u64 host_copy_sources_done = 0;  ///< notes up to this one are copied
    u64 host_copy_big_seq = 0;       ///< last note too large for the table (counts as everywhere)
    std::atomic<u32> producer_tid{0};                 ///< ProducerScope: the thread inside
    std::atomic<const char*> producer_where{nullptr}; ///< and where
    std::atomic<u64> chunk_epoch{1};
public:
    /// bbport pass pool (docs/PASS_POOL.ru.md): the state of one stream of recorded commands,
    /// the render pass and dynamic state it leaves open. The producer uses main_stream; a pass
    /// worker sets tls_stream to its own.
    struct RecordStream {
        /// The chunk commands go into now, and the full ones not handed over yet.
        std::unique_ptr<RecordChunk> record_chunk;
        std::vector<std::unique_ptr<RecordChunk>> full_chunks;
        size_t segment_bytes = 0; ///< closures of the current segment handed over or retired
        /// Ordered tasks recorded in this stream, run after its commands handed over before them.
        std::unique_ptr<RecordChunk> ordered_chunk;
        std::vector<std::unique_ptr<RecordChunk>> ordered_full;
        /// A pass worker's stream: the segment reserved for it and that segment's submission
        /// (the main stream uses current_segment and batch).
        u32 segment = 0;
        SubmissionBatch* batch = nullptr;
        DynamicState dynamic_state;
        RenderState render_state;
        bool is_rendering = false;
        bool pass_split_pending = false;   ///< BB_PASS_MT: a cut waits for the current pass to end
        bool resume_rendering = false;     ///< a cut closed the render pass with render_state
        void* pass_end_caller = nullptr;   ///< BB_PASS_BREAK_TRACE: who ended the last render pass
        CarriedScope* carried_scope = nullptr;
        u64 command_buffer_epoch = 1;
        u64 record_serial = 0;
        u64 pass_epoch = 1;
        u32 pass_crumb_id = 0;
        std::unique_ptr<MultiDrawState> multi_draw_state;
        /// BB_PASS_PRELUDE: the open render pass's prelude (recorded just before its begin), while
        /// commands may still be added to it; null once the pass ended or its chunk was handed over.
        std::shared_ptr<PassPrelude> prelude;
        bool prelude_capture = false; ///< PreludeCapture: Record() goes into `prelude`
        /// BB_VK_GAME_SECONDARIES: commands go straight into this secondary command buffer; the
        /// primary has the matching render pass open. `secondary_abort` latches the first
        /// command that cannot be recorded in a secondary (a pass begin/end, a submission, an
        /// ordered task): the caller discards the buffer and replays inline.
        vk::CommandBuffer secondary_cmdbuf{};
        bool secondary = false;
        bool secondary_abort = false;
        /// The next BeginRendering adds VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT.
        bool next_pass_secondary = false;
        /// The open pass was begun with that bit: a segment cut re-begins it with the bit too
        /// (the executeCommands of the secondary may land in the resumed segment).
        bool pass_secondary_contents = false;
        /// The open pass also accepts inline commands (VK_KHR_maintenance7's CONTENTS_INLINE:
        /// it was begun with both contents bits, or without the secondary one).
        bool pass_inline_contents = false;
    };
    RecordStream main_stream;
    /// BB_V2_READY_B_PASS_TRACE: EndRendering's caller observer (see SetPassEndObserver).
    static inline void (*pass_end_observer)(void*) = nullptr;
    static inline thread_local RecordStream* tls_stream = nullptr;
    /// The thread is a pass pool worker lane (set once for the lane thread's life): it may run
    /// the sequencer's deferred operations or end its direct segment at no time, even between
    /// its streams (a submission from inside a pass seals the stream first).
    static inline thread_local bool tls_pass_worker = false;
    [[nodiscard]] RecordStream& S() noexcept {
        return tls_stream != nullptr ? *tls_stream : main_stream;
    }
    [[nodiscard]] const RecordStream& S() const noexcept {
        return tls_stream != nullptr ? *tls_stream : main_stream;
    }

    /// Pass pool: ends the main stream's segment and reserves the next one for `stream`; the main
    /// stream goes on in the segment after it. False (nothing changes) without threaded
    /// recording, asynchronous submission or a free segment. Producer thread.
    bool ReservePassSegment(RecordStream& stream, RecordStream* prologue = nullptr);
    /// The calling thread records into `stream` (its reserved segment) until SealStream.
    void EnterStream(RecordStream& stream);
    /// Ends the stream's render pass and command buffer and hands its chunks over; the segment
    /// may then be recorded and submitted. On the thread that entered it.
    void SealStream();
    /// Diagnostics: a pass worker reached `what` (once per kind, with the call stack).
    static void ReportInStream(const char* what);
    /// Diagnostics (BB_EXP_POOL_OWNERS): a pass worker took the sequencer's direct path (`what`:
    /// Record while direct_mode is set, any CommandBuffer); once per kind, with the stack.
    static void ReportDirectRecording(const char* what);
    [[nodiscard]] bool InStream() const noexcept {
        return tls_stream != nullptr;
    }

private:
    [[nodiscard]] u32 HandSegment() const noexcept {
        return tls_stream != nullptr ? tls_stream->segment : current_segment;
    }
    [[nodiscard]] SubmissionBatch* HandBatch() const noexcept {
        return tls_stream != nullptr ? tls_stream->batch : batch;
    }
    std::atomic<u32> open_streams{0}; ///< reserved segments not sealed yet
};

} // namespace Vulkan
