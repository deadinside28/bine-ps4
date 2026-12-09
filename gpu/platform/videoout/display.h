// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the display's threads. The vblank thread ticks at the vblank rate (BB_VBLANK_HZ),
// takes queued flips (every (flip_rate + 1) vblanks; with a frame limit or the uncapped presets,
// as soon as they arrive and their slot allows) and signals vblank events. The present thread
// (BB_PRESENT_THREAD=0 keeps it on the vblank thread) does the presenter work - acquire, blit,
// present - in order: that work blocks while the GPU is the bottleneck, and on the vblank thread
// it delayed the game's vblank events (its frame timing jumped).
//
// Lock hierarchy (strictly unidirectional, zero ABBA):
//   0. g_active_display_mutex (Display registration / SetLimit notification)
//   1. Display::request_mutex
//   2. Port::vblank_mutex
//   3. Port::status_mutex
//   4. BbKernel::EventQueue::mutex
//   (Display::present_mutex is an independent leaf lock.)
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>

#include "platform/videoout/videoout.h"

namespace Vulkan {
struct Frame;
}

namespace BbVideoOut {

/// sceVideoOutOpen's thread parameters (unused here).
struct ServiceThreadParams {
    u32 unknown;
    bool set_priority;
    u32 priority;
    bool set_affinity;
    u64 affinity;
};

class Display {
public:
    Display(u32 width, u32 height);
    ~Display();

    /// Opens the port: its handle (1), or an error.
    s32 Open();
    void Close();
    Port* GetPort(s32 handle);

    s32 RegisterBuffers(Port* port, s32 start, void* const* addresses, s32 count,
                        const BufferAttribute* attribute);
    s32 UnregisterBuffers(Port* port, s32 group);
    s32 ChangeBufferAttribute(Port* port, s32 group, const BufferAttribute* attribute);

    /// Queues a flip to buffer `index` (-1: blank). `at_eop`: from the flip interrupt at the end
    /// of a GPU frame (on the command processor's thread); else from any thread. False: the flip
    /// queue is full.
    bool SubmitFlip(Port* port, s32 index, s64 flip_arg, bool at_eop = false);

    /// Handles `GfxFlip` under `BB_VO_FLIP_DEFER_LABEL_WAIT=1`: fast-submits when the display
    /// buffer label is already `1`, or snapshots the presenter frame in stream order and defers
    /// the label readiness wait off the IRQ/CP thread with port and buffer generation guards.
    void HandleEopFlipIrq(s32 port_handle, u64 expected_open_gen, u32 buf_id, u64 expected_buf_gen,
                          s64 flip_arg);

    void WakeDeferredFlips() noexcept;
    [[nodiscard]] bool HasPendingDeferredFlips() const noexcept {
        return pending_deferred_flips.load(std::memory_order_acquire) != 0u;
    }

    [[nodiscard]] bool IsDeadlineWaitEnabled() const noexcept {
        return deadline_wait_;
    }
    [[nodiscard]] bool IsStopping() const noexcept {
        return stop_requested_.load(std::memory_order_acquire);
    }

    /// Wakes VblankThread when observer state, flip_rate, port open/close, or frame limit changes.
    /// Must NOT be called while holding `Port::vblank_mutex` or `Port::status_mutex`.
    void NotifyVblankStateChanged() noexcept;

    /// Wakes the currently active Display instance (if any) in a lifetime-safe manner.
    static void NotifyActiveDisplayStateChanged() noexcept;

    /// Lazily materializes elapsed vblank ticks up to `now` on `port` (drift-free `base + total * P`
    /// phase), replaying pending vblank equeue hints and waking `WaitVblank` waiters if present.
    /// Caller MUST hold `port.vblank_mutex`.
    u64 MaterializeVblankTicksLocked(Port& port,
                                     std::chrono::steady_clock::time_point now) noexcept;

    [[nodiscard]] u64 VblankWakeupCount() const noexcept {
        return vblank_wakeups_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::thread::native_handle_type VblankThreadNativeHandle() noexcept {
        return vblank_thread.native_handle();
    }

private:
    struct Request {
        void* frame = nullptr;
        Port* port = nullptr;
        s64 flip_arg = 0;
        s32 index = -1;
        bool eop = false;
        std::chrono::steady_clock::time_point queued_at{};
    };

    struct DeferredFlipEntry {
        s32 port_handle = -1;
        Port* port = nullptr;
        u64 expected_open_gen = 0;
        u32 buf_id = 0;
        u64 expected_buf_gen = 0;
        s64 flip_arg = 0;
        u64 producer_submit_tick = 0;
        void* prepared_frame = nullptr;
        bool has_prepared_frame = false;
        bool has_gpu_signal = false;
        std::chrono::steady_clock::time_point deadline{};
        bool executed = false;
    };

    [[nodiscard]] bool IsFlipTargetValid(const Port* port, u64 expected_open_gen, u32 buf_id,
                                         u64 expected_buf_gen) const noexcept;
    bool SubmitPreparedFlip(Port* port, s32 index, s64 flip_arg, bool at_eop, void* prepared_frame,
                            bool has_prepared_frame, u64 expected_open_gen, u64 expected_buf_gen);
    void EnqueuePreparedFlipRequest(Port* port, s32 index, s64 flip_arg, bool at_eop, void* frame);
    void RecycleDroppedPreparedFrame(void* frame);
    void DeferredFlipLoop(std::stop_token stop);

    void InitVblankPhaseLocked(Port& port, std::chrono::steady_clock::time_point now,
                               u64 initial_count) noexcept;
    void QueueFlip(Port* port, s32 index, s64 flip_arg, bool at_eop);
    bool TakeRequest(Request& request);
    void Flip(const Request& request, std::chrono::steady_clock::time_point flip_now);
    void DrawBlankFrame();
    void VblankThread(std::stop_token stop);
    void VblankThreadDeadlineWait(std::stop_token stop);
    void PresentThread(std::stop_token stop);
    void RunPresenter(std::function<void()> work, bool only_if_idle = false);

    bool deadline_wait_ = false;
    bool decouple_flip_ = true;
    bool honest_flips_ = false;
    bool pace_catchup_ = false;
    bool frame_stats_enabled_ = false;
    u32 flip_ahead_frames_ = 1u;
    u64 world_draws_threshold_ = 150ull;
    u64 last_world_draws_ = 0;
    std::chrono::steady_clock::time_point last_world_flip_tp_{};
    bool has_last_world_flip_ = false;
    u64 flip_timeline_seq_ = 0;

    std::mutex present_mutex;
    std::condition_variable_any present_cv;
    std::deque<std::function<void()>> present_work;
    bool present_busy = false;
    bool separate_present = true;
    std::jthread present_thread; ///< before vblank_thread: destroyed after it

    std::mutex request_mutex;
    std::condition_variable request_cv; ///< flip queued or vblank/pacing state changed
    std::queue<Request> requests;
    std::shared_ptr<DeferredFlipWakeState> wake_state;
    std::deque<DeferredFlipEntry> deferred_flips;
    std::atomic<u32> pending_deferred_flips{0};
    std::atomic<bool> deferred_flip_started{false};
    u64 state_epoch_ = 0; ///< protected by request_mutex
    std::atomic<bool> stop_requested_{false};
    std::atomic<u64> vblank_wakeups_{0};
    Port main_port;
    std::jthread vblank_thread;
    std::jthread deferred_flip_thread;
};

} // namespace BbVideoOut
