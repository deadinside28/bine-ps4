// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "platform/ps4_common.h"
#include "platform/errors.h"
#include "platform/kernel.h"
#include "platform/kernel/event_queue.h"
#include "platform/videoout/display.h"
#include "platform/ps4_host_bridge.h"
#include "platform/videoout/frame_stats.h"
#include "cp/command_processor.h"
#include "bbport_frame_rate.h"

extern std::unique_ptr<BbCp::CommandProcessor> liverpool;

namespace BbVideoOut {

namespace {

constinit std::mutex g_active_display_mutex;
constinit Display* g_active_display = nullptr;

inline BineVoBufferGroup ToVoGroup(const BufferAttributeGroup& group) noexcept {
    BineVoBufferGroup out{};
    out.is_occupied = group.is_occupied ? 1u : 0u;
    out.pixel_format = static_cast<u32>(group.attrib.pixel_format);
    out.tiling_mode = static_cast<s32>(group.attrib.tiling_mode);
    out.aspect_ratio = group.attrib.aspect_ratio;
    out.width = group.attrib.width;
    out.height = group.attrib.height;
    out.pitch_in_pixel = group.attrib.pitch_in_pixel;
    out.option = group.attrib.option;
    return out;
}
/// The game shows its world now (Display::Flip): the pad recording clock runs (bbgpu_world_active).
std::atomic<bool> world_active{false};
/// Microseconds of world frames (each flip's interval while the world is shown): the pad clock.
std::atomic<u64> world_us{0};

constexpr s32 ErrorInvalidValue = s32(0x80290001);
constexpr s32 ErrorInvalidPitch = s32(0x80290004);
constexpr s32 ErrorInvalidTilingMode = s32(0x80290007);
constexpr s32 ErrorInvalidAspectRatio = s32(0x80290008);
constexpr s32 ErrorResourceBusy = s32(0x80290009);
constexpr s32 ErrorNoEmptySlot = s32(0x8029000F);
constexpr s32 ErrorSlotOccupied = s32(0x80290010);

/// The checks both registering and changing an attribute make.
s32 CheckAttribute(const BufferAttribute& attribute) {
    if (attribute.reserved0 != 0 || attribute.reserved1 != 0) {
        LOG_ERROR(Lib_VideoOut, "buffer attribute: reserved fields set");
        return ErrorInvalidValue;
    }
    if (attribute.aspect_ratio != 0) {
        LOG_ERROR(Lib_VideoOut, "buffer attribute: aspect ratio {}", attribute.aspect_ratio);
        return ErrorInvalidAspectRatio;
    }
    if (attribute.width > attribute.pitch_in_pixel) {
        LOG_ERROR(Lib_VideoOut, "buffer attribute: width {} over pitch {}", attribute.width,
                  attribute.pitch_in_pixel);
        return ErrorInvalidPitch;
    }
    if (attribute.tiling_mode != TilingMode::Tile && attribute.tiling_mode != TilingMode::Linear) {
        LOG_ERROR(Lib_VideoOut, "buffer attribute: tiling mode {}", s32(attribute.tiling_mode));
        return ErrorInvalidTilingMode;
    }
    return BbErr::Ok;
}

bool TriggerEventHandle(s64 handle, InternalEvent event, u64 payload) {
    if (auto* queue = BbKernel::FindQueue(handle)) {
        // The hint: event id in the low byte, the flip argument or vblank count from bit 16.
        return queue->Trigger(u64(event), BbKernel::Event::VideoOut,
                              reinterpret_cast<void*>(u64(event) | (payload << 16)));
    }
    return false;
}

void TriggerEvents(const std::vector<s64>& queues, InternalEvent event, u64 payload) {
    for (const s64 handle : queues) {
        TriggerEventHandle(handle, event, payload);
    }
}

void RemoveEvents(std::vector<s64>& queues, InternalEvent event) {
    for (const s64 handle : queues) {
        if (auto* queue = BbKernel::FindQueue(handle)) {
            queue->Remove(u64(event), BbKernel::Event::VideoOut);
        }
    }
    queues.clear();
}

} // namespace

bool VoFlipDeferLabelWaitEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if ((cur & 2ull) != 0ull && static_cast<u32>(cur >> 32) == ep) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_VO_FLIP_DEFER_LABEL_WAIT") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

Display::Display(u32 width, u32 height)
    : wake_state{std::make_shared<DeferredFlipWakeState>()} {
    main_port.defer_wake = wake_state.get();
    main_port.resolution.full_width = s32(width);
    main_port.resolution.full_height = s32(height);
    main_port.resolution.pane_width = s32(width);
    main_port.resolution.pane_height = s32(height);

    deadline_wait_ = bb_env_on("BB_VBLANK_DEADLINE_WAIT") != 0;
    decouple_flip_ = !bb_env_off("BB_VBLANK_DECOUPLE_FLIP");
    honest_flips_ = bb_env_on("BB_HONEST_FLIPS") != 0;
    pace_catchup_ = bb_env_on("BB_PACE_CATCHUP") != 0;
    frame_stats_enabled_ = FrameStatsEnabled();
    separate_present = !bb_env_off("BB_PRESENT_THREAD");
    if (const char* env = bb_env("BB_FLIP_AHEAD")) {
        flip_ahead_frames_ = u32(std::max(0, std::atoi(env)));
    }
    if (const char* env = bb_env("BB_PAD_WORLD_DRAWS"); env && *env) {
        world_draws_threshold_ = std::strtoull(env, nullptr, 10);
    }

    if (deadline_wait_) {
        std::scoped_lock lock{main_port.vblank_mutex};
        InitVblankPhaseLocked(main_port, std::chrono::steady_clock::now(), 1ull);
    }
    {
        std::scoped_lock lock{g_active_display_mutex};
        g_active_display = this;
    }
    if (separate_present) {
        present_thread = std::jthread([this](std::stop_token stop) { PresentThread(stop); });
    }
    if (deadline_wait_) {
        vblank_thread =
            std::jthread([this](std::stop_token stop) { VblankThreadDeadlineWait(stop); });
    } else {
        vblank_thread = std::jthread([this](std::stop_token stop) { VblankThread(stop); });
    }
}

Display::~Display() {
    if (deferred_flip_started.load(std::memory_order_acquire)) {
        deferred_flip_thread.request_stop();
        WakeDeferredFlips();
        if (deferred_flip_thread.joinable()) {
            deferred_flip_thread.join();
        }
    }
    main_port.defer_wake = nullptr;
    {
        std::scoped_lock lock{g_active_display_mutex};
        if (g_active_display == this) {
            g_active_display = nullptr;
        }
    }
    if (vblank_thread.joinable()) {
        vblank_thread.request_stop();
        {
            std::scoped_lock lock{request_mutex};
            stop_requested_.store(true, std::memory_order_release);
            ++state_epoch_;
        }
        request_cv.notify_all();
        main_port.vblank_cv.notify_all();
        vblank_thread.join();
    }
    if (present_thread.joinable()) {
        present_thread.request_stop();
        present_thread.join();
    }
}

void Display::NotifyVblankStateChanged() noexcept {
    {
        std::scoped_lock lock{request_mutex};
        ++state_epoch_;
    }
    request_cv.notify_one();
}

void Display::NotifyActiveDisplayStateChanged() noexcept {
    std::scoped_lock lock{g_active_display_mutex};
    if (g_active_display && g_active_display->IsDeadlineWaitEnabled()) {
        g_active_display->NotifyVblankStateChanged();
    }
}

void Display::InitVblankPhaseLocked(Port& port, std::chrono::steady_clock::time_point now,
                                    u64 initial_count) noexcept {
    const u32 hz = std::max(1u, BinePs4::GetVblankFrequency());
    port.vblank_period_ns = std::max<u64>(1ull, 1'000'000'000ull / hz);
    const u64 tsc_hz = Libraries::Kernel::sceKernelGetTscFrequency();
    port.vblank_tsc_hz = tsc_hz != 0 ? tsc_hz : BinePs4::Host::TscFrequency();
    if (port.vblank_tsc_hz == 0) {
        port.vblank_tsc_hz = 1'000'000'000ull;
    }

    port.vblank_base_tp = now;
    port.vblank_anchor_tp = now;
    port.vblank_base_count = initial_count;
    port.vblank_total_ticks = 0;
    ++port.vblank_phase_epoch;

    if (initial_count > 0) {
        const u64 pt_now = Libraries::Kernel::sceKernelGetProcessTime();
        const u64 tsc_now = Libraries::Kernel::sceKernelReadTsc();
        port.vblank_status.count = initial_count;
        port.vblank_status.process_time = std::max(port.vblank_status.process_time, pt_now);
        port.vblank_status.tsc = std::max(port.vblank_status.tsc, tsc_now);
    } else {
        port.vblank_status = {};
    }
}

u64 Display::MaterializeVblankTicksLocked(Port& port,
                                          std::chrono::steady_clock::time_point now) noexcept {
    if (now <= port.vblank_anchor_tp) {
        return 0;
    }
    const u64 delta_ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - port.vblank_anchor_tp).count());
    const u64 elapsed_ticks = delta_ns / port.vblank_period_ns;
    if (elapsed_ticks == 0) {
        return 0;
    }

    const u64 prev_count = port.vblank_status.count;
    if (!port.vblank_queues.empty()) {
        // DisplayData's event delivery counter is 4 bits (saturating at 15) and retains the latest
        // payload in bits 16..63, so replaying at most the last 16 ticks is O(1) and bit-exact.
        // Dead equeue handles (deleted via sceKernelDeleteEqueue or EV_DELETE without a preceding
        // sceVideoOutDeleteVblankEvent) are pruned automatically so bb:Vblank returns to lazy wait.
        const u64 replay = std::min<u64>(elapsed_ticks, 16ull);
        const u64 first_payload = prev_count + (elapsed_ticks - replay);
        bool any_dead = false;
        for (u64 i = 0; i < replay; ++i) {
            const u64 payload = first_payload + i;
            for (std::size_t q = 0; q < port.vblank_queues.size();) {
                if (TriggerEventHandle(port.vblank_queues[q], InternalEvent::Vblank, payload)) {
                    ++q;
                } else {
                    port.vblank_queues.erase(port.vblank_queues.begin() +
                                             static_cast<std::ptrdiff_t>(q));
                    any_dead = true;
                }
            }
            if (port.vblank_queues.empty()) {
                break;
            }
        }
        if (any_dead) {
            port.has_vblank_equeue_listeners.store(!port.vblank_queues.empty(),
                                                   std::memory_order_release);
        }
    }

    port.vblank_total_ticks += elapsed_ticks;
    const u64 total_ns = port.vblank_total_ticks * port.vblank_period_ns;
    port.vblank_anchor_tp = port.vblank_base_tp + std::chrono::nanoseconds(total_ns);
    const u64 rem_ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - port.vblank_anchor_tp).count());

    // Anchor process_time and tsc to the live kernel/hardware clocks minus the sub-period age
    // (now - anchor_tp), preserving exact tick-boundary phase with zero multi-hour NTP/RDTSC skew.
    const u64 pt_now = Libraries::Kernel::sceKernelGetProcessTime();
    const u64 tsc_now = Libraries::Kernel::sceKernelReadTsc();
    const u64 rem_us = rem_ns / 1'000ull;
    const u64 rem_tsc = static_cast<u64>(
        (static_cast<unsigned __int128>(rem_ns) * port.vblank_tsc_hz) / 1'000'000'000ull);
    const u64 anchor_pt = pt_now > rem_us ? (pt_now - rem_us) : pt_now;
    const u64 anchor_tsc = tsc_now > rem_tsc ? (tsc_now - rem_tsc) : tsc_now;

    port.vblank_status.count = port.vblank_base_count + port.vblank_total_ticks;
    if (pt_now != 0) {
        port.vblank_status.process_time =
            std::max<u64>(port.vblank_status.process_time + u64{1}, anchor_pt);
    }
    if (tsc_now != 0) {
        port.vblank_status.tsc = std::max<u64>(port.vblank_status.tsc + u64{1}, anchor_tsc);
    }

    if (port.vblank_waiters > 0) {
        port.vblank_cv.notify_all();
    }
    return elapsed_ticks;
}

s32 Display::Open() {
    {
        std::scoped_lock req_lock{request_mutex};
        if (main_port.is_open.load(std::memory_order_acquire)) {
            return ErrorResourceBusy;
        }
        if (deadline_wait_) {
            std::scoped_lock vb_lock{main_port.vblank_mutex};
            const auto now = std::chrono::steady_clock::now();
            MaterializeVblankTicksLocked(main_port, now);
            if (main_port.vblank_status.count == 0) {
                InitVblankPhaseLocked(main_port, now, 1ull);
            }
        }
        main_port.open_generation.fetch_add(1u, std::memory_order_acq_rel);
        main_port.is_open.store(true, std::memory_order_release);
        if (liverpool) {
            liverpool->SetVoPort(&main_port);
        }
    }
    if (deadline_wait_) {
        NotifyVblankStateChanged();
    }
    if (VoFlipDeferLabelWaitEnabled() && wake_state) {
        std::scoped_lock lk{wake_state->mutex};
        if (!deferred_flip_started.load(std::memory_order_relaxed)) {
            deferred_flip_thread =
                std::jthread([this](std::stop_token stop) { DeferredFlipLoop(stop); });
            deferred_flip_started.store(true, std::memory_order_release);
        }
    }
    return 1;
}

void Display::Close() {
    Port& port = main_port;
    std::vector<s64> flip_q;
    std::vector<s64> vblank_q;
    {
        std::scoped_lock req_lock{request_mutex};
        while (!requests.empty()) {
            requests.pop();
        }
        port.is_open.store(false, std::memory_order_release);
        port.open_generation.fetch_add(1u, std::memory_order_acq_rel);
        for (auto& bgen : port.buffer_generations) {
            bgen.fetch_add(1u, std::memory_order_acq_rel);
        }
        port.flip_rate.store(0, std::memory_order_release);
        port.prev_index = -1;
        ++state_epoch_;
    }
    {
        std::scoped_lock vb_lock{port.vblank_mutex};
        port.buffer_labels.fill(0);
        port.released_ahead.fill(0);
        port.last_queued = -1;
        port.vblank_status = {};
        if (deadline_wait_) {
            InitVblankPhaseLocked(port, std::chrono::steady_clock::now(), 0ull);
        }
        vblank_q.swap(port.vblank_queues);
        port.has_vblank_equeue_listeners.store(false, std::memory_order_release);
    }
    {
        std::scoped_lock st_lock{port.status_mutex};
        port.groups = {};
        port.buffers.fill({});
        port.flip_status = {};
        flip_q.swap(port.flip_queues);
    }
    RemoveEvents(flip_q, InternalEvent::Flip);
    RemoveEvents(vblank_q, InternalEvent::Vblank);
    port.label_cv.notify_all();
    port.vblank_cv.notify_all();
    WakeDeferredFlips();
    if (deadline_wait_) {
        request_cv.notify_one();
    }
}

Port* Display::GetPort(s32 handle) {
    return handle == 1 ? &main_port : nullptr;
}

s32 Display::RegisterBuffers(Port* port, s32 start, void* const* addresses, s32 count,
                             const BufferAttribute* attribute) {
    const auto free_group = std::ranges::find_if(
        port->groups, [](const BufferAttributeGroup& group) { return !group.is_occupied; });
    if (free_group == port->groups.end()) {
        return ErrorNoEmptySlot;
    }
    const s32 group_index = s32(free_group - port->groups.begin());
    if (start < 0 || count < 0 || std::size_t(start + count) > MaxDisplayBuffers) {
        LOG_ERROR(Lib_VideoOut, "too many display buffers: from {}, {}", start, count);
        return ErrorInvalidValue;
    }
    const auto first = port->buffers.begin() + start;
    if (std::any_of(first, first + count,
                    [](const DisplayBuffer& buffer) { return buffer.group_index != -1; })) {
        return ErrorSlotOccupied;
    }
    if (const s32 error = CheckAttribute(*attribute)) {
        return error;
    }
    LOG_INFO(Lib_VideoOut,
             "display buffers {} to {}: {}x{} pitch {} format {:#x} tiling {} option {:#x}",
             start, start + count - 1, attribute->width, attribute->height,
             attribute->pitch_in_pixel, u32(attribute->pixel_format),
             s32(attribute->tiling_mode), attribute->option);

    auto& slot = port->groups[group_index];
    slot.attrib = *attribute;
    slot.is_occupied = true;
    const auto* render = BinePs4::Render();
    for (s32 i = 0; i < count; i++) {
        const auto address = reinterpret_cast<uintptr_t>(addresses[i]);
        port->buffers[start + i] = {group_index, address, 0};
        port->buffer_generations[start + i].fetch_add(1u, std::memory_order_acq_rel);
        if (render && render->frame_capture_add_display_buffer) {
            render->frame_capture_add_display_buffer(nullptr, address);
        }
        __atomic_store_n(&port->buffer_labels[start + i], 0ull, __ATOMIC_RELEASE);
        port->SignalVoLabel();
        const BineVoBufferGroup vo_group = ToVoGroup(slot);
        if (render && render->presenter_register_vo_surface) {
            render->presenter_register_vo_surface(&vo_group, address);
        }
    }
    return group_index;
}

s32 Display::UnregisterBuffers(Port* port, s32 group) {
    if (group < 0 || std::size_t(group) >= MaxDisplayBufferGroups ||
        !port->groups[group].is_occupied) {
        LOG_ERROR(Lib_VideoOut, "no display buffer group {}", group);
        return ErrorInvalidValue;
    }
    {
        std::scoped_lock lock{request_mutex, port->status_mutex};
        port->groups[group].is_occupied = false;
        for (std::size_t idx = 0; idx < MaxDisplayBuffers; ++idx) {
            if (port->buffers[idx].group_index == group) {
                port->buffers[idx].group_index = -1;
                port->buffer_generations[idx].fetch_add(1u, std::memory_order_acq_rel);
            }
        }
    }
    WakeDeferredFlips();
    return BbErr::Ok;
}

s32 Display::ChangeBufferAttribute(Port* port, s32 group, const BufferAttribute* attribute) {
    if (group < 0 || std::size_t(group) >= MaxDisplayBufferGroups ||
        !port->groups[group].is_occupied) {
        LOG_ERROR(Lib_VideoOut, "no display buffer group {}", group);
        return ErrorInvalidValue;
    }
    if (const s32 error = CheckAttribute(*attribute)) {
        return error;
    }
    std::scoped_lock lock{port->status_mutex};
    port->groups[group].attrib = *attribute;
    return BbErr::Ok;
}

bool Display::SubmitFlip(Port* port, s32 index, s64 flip_arg, bool at_eop) {
    const u64 submit_tsc = Libraries::Kernel::sceKernelReadTsc();
    {
        std::scoped_lock lock{port->status_mutex};
        if (index != -1 && port->flip_status.flip_pending_num > 16) {
            LOG_ERROR(Lib_VideoOut, "flip queue full");
            return false;
        }
        // Counted together: the flips queued here plus the ones the GPU still shows.
        auto& status = port->flip_status;
        status.flip_pending_num += 1;
        if (at_eop) {
            status.gc_queue_num += 1;
        }
        status.submit_tsc = submit_tsc;
    }
    if (at_eop || !liverpool) {
        QueueFlip(port, index, flip_arg, at_eop);
    } else {
        // The frame is prepared on the command processor's thread, in order with its work.
        liverpool->SendCommand([=, this] { QueueFlip(port, index, flip_arg, false); });
    }
    return true;
}

void Display::WakeDeferredFlips() noexcept {
    if (wake_state) {
        std::scoped_lock lk{wake_state->mutex};
        wake_state->cv.notify_all();
    }
}

bool Display::IsFlipTargetValid(const Port* port, u64 expected_open_gen, u32 buf_id,
                                u64 expected_buf_gen) const noexcept {
    return port != nullptr && port->is_open.load(std::memory_order_acquire) &&
           port->open_generation.load(std::memory_order_acquire) == expected_open_gen &&
           buf_id < MaxDisplayBuffers &&
           port->buffer_generations[buf_id].load(std::memory_order_acquire) == expected_buf_gen &&
           port->buffers[buf_id].group_index >= 0;
}

void Display::RecycleDroppedPreparedFrame(void* frame) {
    if (!frame) {
        return;
    }
    RunPresenter([frame] {
        if (const auto* render = BinePs4::Render(); render && render->presenter_present) {
            render->presenter_present(frame, 0, 0);
        }
    });
}

void Display::EnqueuePreparedFlipRequest(Port* port, s32 index, s64 flip_arg, bool at_eop,
                                         void* frame) {
    // BB_FLIP_AHEAD (default 1, 0 off): the buffer shown before this flip goes back to the game
    // when this flip is queued instead of when it is shown at the next vblank. A game with two
    // display buffers otherwise waits for a vblank whenever a frame takes a little longer than
    // one (45-55 FPS shown as 30/60 alternating). End-of-pipe flips only: they are queued once
    // the GPU has finished the frame (honest labels), so as on the console the game starts a
    // frame only after the GPU finished the one before. (Giving back this flip's own buffer let
    // it run two frames ahead: another game rewrote per-frame data the GPU had still to read,
    // garbage indirect draws lost the device, shader code read zero.) The frame has its own copy
    // of the buffer, recorded before any later drawing into it. At most BB_FLIP_AHEAD flips wait
    // to be shown.
    const auto queued_at =
        deadline_wait_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    int released = -1;
    bool notify_vblank = true;
    {
        // Strict lock hierarchy: Level 1 (request_mutex) -> Level 2 (vblank_mutex).
        // Updating released_ahead before publishing the Request ensures VblankThread::Flip cannot
        // pop and process the Request before released_ahead[released] is incremented.
        std::scoped_lock req_lock{request_mutex};
        const bool was_empty = requests.empty();
        const bool ahead = index >= 0 && at_eop && requests.size() < flip_ahead_frames_;
        {
            std::scoped_lock vb_lock{port->vblank_mutex};
            if (ahead && port->last_queued >= 0 && port->last_queued != index) {
                released = port->last_queued;
                ++port->released_ahead[released];
                __atomic_store_n(&port->buffer_labels[released], 0ull, __ATOMIC_RELEASE);
            }
            port->last_queued = index;
        }
        requests.push({frame, port, flip_arg, index, at_eop, queued_at});
        notify_vblank = was_empty || !deadline_wait_;
    }
    if (released >= 0) {
        port->label_cv.notify_all();
        WakeDeferredFlips();
    }
    if (notify_vblank) {
        request_cv.notify_one();
    }
}

bool Display::SubmitPreparedFlip(Port* port, s32 index, s64 flip_arg, bool at_eop,
                                 void* prepared_frame, bool has_prepared_frame,
                                 u64 expected_open_gen, u64 expected_buf_gen) {
    if (!has_prepared_frame) {
        {
            std::scoped_lock guard_lock{request_mutex, port->status_mutex};
            if (index >= 0 &&
                !IsFlipTargetValid(port, expected_open_gen, static_cast<u32>(index),
                                   expected_buf_gen)) {
                return true;
            }
            if (index != -1 && port->flip_status.flip_pending_num > 16) {
                LOG_ERROR(Lib_VideoOut, "flip queue full");
                return false;
            }
            auto& status = port->flip_status;
            status.flip_pending_num += 1;
            if (at_eop) {
                status.gc_queue_num += 1;
            }
            status.submit_tsc = Libraries::Kernel::sceKernelReadTsc();
        }
        QueueFlip(port, index, flip_arg, at_eop);
        return true;
    }

    const auto queued_at =
        deadline_wait_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    int released = -1;
    bool notify_vblank = true;
    {
        // Strict lock hierarchy: Level 1 (request_mutex) -> Level 3 (status_mutex),
        // then Level 1 (request_mutex) -> Level 2 (vblank_mutex).
        std::scoped_lock req_lock{request_mutex};
        {
            std::scoped_lock st_lock{port->status_mutex};
            if (index >= 0 &&
                !IsFlipTargetValid(port, expected_open_gen, static_cast<u32>(index),
                                   expected_buf_gen)) {
                if (prepared_frame != nullptr) {
                    RecycleDroppedPreparedFrame(prepared_frame);
                }
                return true;
            }
            if (index != -1 && port->flip_status.flip_pending_num > 16) {
                LOG_ERROR(Lib_VideoOut, "flip queue full");
                if (prepared_frame != nullptr) {
                    RecycleDroppedPreparedFrame(prepared_frame);
                }
                return false;
            }
            auto& status = port->flip_status;
            status.flip_pending_num += 1;
            if (at_eop) {
                status.gc_queue_num += 1;
            }
            status.submit_tsc = Libraries::Kernel::sceKernelReadTsc();
        }
        const bool was_empty = requests.empty();
        const bool ahead = index >= 0 && at_eop && requests.size() < flip_ahead_frames_;
        {
            std::scoped_lock vb_lock{port->vblank_mutex};
            if (ahead && port->last_queued >= 0 && port->last_queued != index) {
                released = port->last_queued;
                ++port->released_ahead[released];
                __atomic_store_n(&port->buffer_labels[released], 0ull, __ATOMIC_RELEASE);
            }
            port->last_queued = index;
        }
        requests.push({prepared_frame, port, flip_arg, index, at_eop, queued_at});
        notify_vblank = was_empty || !deadline_wait_;
    }
    if (released >= 0) {
        port->label_cv.notify_all();
        WakeDeferredFlips();
    }
    if (notify_vblank) {
        request_cv.notify_one();
    }
    return true;
}

void Display::HandleEopFlipIrq(s32 port_handle, u64 expected_open_gen, u32 buf_id,
                               u64 expected_buf_gen, s64 flip_arg) {
    Port* const port = GetPort(port_handle);
    if (!IsFlipTargetValid(port, expected_open_gen, buf_id, expected_buf_gen)) {
        return;
    }

    // Fast path: label is already 1 and no earlier deferred flip is waiting ahead in FIFO order.
    if (__atomic_load_n(&port->buffer_labels[buf_id], __ATOMIC_ACQUIRE) == 1 &&
        pending_deferred_flips.load(std::memory_order_acquire) == 0u) {
        const bool queued = SubmitPreparedFlip(port, s32(buf_id), flip_arg, true, nullptr, false,
                                               expected_open_gen, expected_buf_gen);
        ASSERT_MSG(queued, "end-of-pipe flip refused");
        return;
    }

    // Deferred path: snapshot the display buffer in stream order on this CP/recording thread
    // before any subsequent submission can draw into the same buffer, immediately ensure the
    // producer tick is flushed, and hand label waiting off to `bb:VoDeferFlip`.
    void* const rast = BbCp::ActiveRasterizer();
    const BineRenderHostOps* const render = BinePs4::Render();
    const u64 producer_submit_tick =
        (rast && render && render->rasterizer_current_tick) ? render->rasterizer_current_tick(rast)
                                                            : 0ull;

    bool has_gpu_signal = false;
    if (rast && render && render->rasterizer_signal_after_gpu && wake_state) {
        auto* wake_ref = new std::shared_ptr<DeferredFlipWakeState>(wake_state);
        render->rasterizer_signal_after_gpu(
            rast,
            +[](void* ctx) {
                auto* sp = static_cast<std::shared_ptr<DeferredFlipWakeState>*>(ctx);
                if (sp && *sp) {
                    std::scoped_lock lk{(*sp)->mutex};
                    (*sp)->cv.notify_all();
                }
            },
            wake_ref,
            +[](void* ctx) { delete static_cast<std::shared_ptr<DeferredFlipWakeState>*>(ctx); },
            0, 0, 0);
        has_gpu_signal = true;
    }

    void* prepared_frame = nullptr;
    bool has_prepared_frame = false;
    if (render && render->presenter_prepare_frame) {
        BineVoBufferGroup vo_group{};
        uintptr_t address_left = 0;
        bool valid_buf = false;
        {
            std::scoped_lock lock{request_mutex, port->status_mutex};
            if (IsFlipTargetValid(port, expected_open_gen, buf_id, expected_buf_gen)) {
                const DisplayBuffer& buffer = port->buffers[buf_id];
                vo_group = ToVoGroup(port->groups[buffer.group_index]);
                address_left = buffer.address_left;
                valid_buf = true;
            }
        }
        if (!valid_buf) {
            return;
        }
        prepared_frame = render->presenter_prepare_frame(&vo_group, address_left);
        has_prepared_frame = true;
    }

    // If `producer_submit_tick` has still not been submitted (e.g. headless mode or separate
    // rasterizer stream), request an immediate flush so the GPU/worker can write the VO label.
    if (rast && render) {
        const u64 after_tick =
            render->rasterizer_current_tick ? render->rasterizer_current_tick(rast) : 0ull;
        const bool still_unsubmitted =
            (producer_submit_tick != 0ull && after_tick == producer_submit_tick) ||
            (render->rasterizer_has_unsubmitted_signals &&
             render->rasterizer_has_unsubmitted_signals(rast) != 0);
        if (still_unsubmitted) {
            if (render->rasterizer_pipe_signals && render->rasterizer_pipe_signals(rast) != 0 &&
                render->rasterizer_request_signal_flush) {
                render->rasterizer_request_signal_flush(rast);
            } else {
                if (render->rasterizer_flush_pending_game_vk_spans) {
                    render->rasterizer_flush_pending_game_vk_spans(rast, 1);
                }
                if (render->rasterizer_flush) {
                    render->rasterizer_flush(rast);
                }
            }
        }
    }

    if (__atomic_load_n(&port->buffer_labels[buf_id], __ATOMIC_ACQUIRE) == 1 &&
        pending_deferred_flips.load(std::memory_order_acquire) == 0u) {
        const bool queued = SubmitPreparedFlip(port, s32(buf_id), flip_arg, true, prepared_frame,
                                               has_prepared_frame, expected_open_gen,
                                               expected_buf_gen);
        ASSERT_MSG(queued, "end-of-pipe flip refused");
        return;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    {
        std::scoped_lock lk{wake_state->mutex};
        pending_deferred_flips.fetch_add(1u, std::memory_order_acq_rel);
        deferred_flips.push_back(DeferredFlipEntry{
            .port_handle = port_handle,
            .port = port,
            .expected_open_gen = expected_open_gen,
            .buf_id = buf_id,
            .expected_buf_gen = expected_buf_gen,
            .flip_arg = flip_arg,
            .producer_submit_tick = producer_submit_tick,
            .prepared_frame = prepared_frame,
            .has_prepared_frame = has_prepared_frame,
            .has_gpu_signal = has_gpu_signal,
            .deadline = deadline,
            .executed = false,
        });
        if (!deferred_flip_started.load(std::memory_order_relaxed)) {
            deferred_flip_thread =
                std::jthread([this](std::stop_token stop) { DeferredFlipLoop(stop); });
            deferred_flip_started.store(true, std::memory_order_release);
        }
        wake_state->cv.notify_one();
    }
}

void Display::DeferredFlipLoop(std::stop_token stop) {
    BinePs4::SetCurrentThreadName("bb:VoDeferFlip");
    while (!stop.stop_requested()) {
        DeferredFlipEntry entry{};
        {
            std::unique_lock lk{wake_state->mutex};
            if (!wake_state->cv.wait(lk, stop, [this] { return !deferred_flips.empty(); })) {
                break;
            }
            while (!stop.stop_requested()) {
                const DeferredFlipEntry& front = deferred_flips.front();
                if (!IsFlipTargetValid(front.port, front.expected_open_gen, front.buf_id,
                                       front.expected_buf_gen)) {
                    break;
                }
                if (__atomic_load_n(&front.port->buffer_labels[front.buf_id], __ATOMIC_ACQUIRE) ==
                    1) {
                    break;
                }
                const auto now = std::chrono::steady_clock::now();
                if (now >= front.deadline) {
                    break;
                }
                const auto wait_until =
                    front.has_gpu_signal
                        ? front.deadline
                        : std::min(front.deadline, now + std::chrono::microseconds(500));
                (void)wake_state->cv.wait_until(lk, stop, wait_until, [&] {
                    const DeferredFlipEntry& cur = deferred_flips.front();
                    return !IsFlipTargetValid(cur.port, cur.expected_open_gen, cur.buf_id,
                                              cur.expected_buf_gen) ||
                           __atomic_load_n(&cur.port->buffer_labels[cur.buf_id],
                                           __ATOMIC_ACQUIRE) == 1;
                });
            }
            if (stop.stop_requested()) {
                break;
            }
            entry = std::move(deferred_flips.front());
            deferred_flips.pop_front();
            if (entry.executed) {
                pending_deferred_flips.fetch_sub(1u, std::memory_order_acq_rel);
                continue;
            }
            entry.executed = true;
        }

        if (!IsFlipTargetValid(entry.port, entry.expected_open_gen, entry.buf_id,
                               entry.expected_buf_gen)) {
            if (entry.prepared_frame != nullptr) {
                RecycleDroppedPreparedFrame(entry.prepared_frame);
            }
            pending_deferred_flips.fetch_sub(1u, std::memory_order_acq_rel);
            continue;
        }

        const u64 label_val =
            __atomic_load_n(&entry.port->buffer_labels[entry.buf_id], __ATOMIC_ACQUIRE);
        if (label_val != 1) {
            static std::atomic<u32> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
                std::printf("VideoOut: flip of buffer %u before its label (%llu): shown anyway\n",
                            entry.buf_id, static_cast<unsigned long long>(label_val));
            }
        }

        const bool queued = SubmitPreparedFlip(entry.port, s32(entry.buf_id), entry.flip_arg, true,
                                               entry.prepared_frame, entry.has_prepared_frame,
                                               entry.expected_open_gen, entry.expected_buf_gen);
        pending_deferred_flips.fetch_sub(1u, std::memory_order_acq_rel);
        ASSERT_MSG(queued, "end-of-pipe flip refused");
    }

    std::scoped_lock lk{wake_state->mutex};
    while (!deferred_flips.empty()) {
        DeferredFlipEntry dropped = std::move(deferred_flips.front());
        deferred_flips.pop_front();
        pending_deferred_flips.fetch_sub(1u, std::memory_order_acq_rel);
        if (dropped.prepared_frame != nullptr) {
            RecycleDroppedPreparedFrame(dropped.prepared_frame);
        }
    }
}

void Display::QueueFlip(Port* port, s32 index, s64 flip_arg, bool at_eop) {
    void* frame = nullptr;
    if (index == -1) {
        // No buffer named: the composer gets a blank frame.
        if (const auto* render = BinePs4::Render(); render && render->presenter_prepare_blank_frame) {
            frame = render->presenter_prepare_blank_frame(0);
        }
    } else {
        const DisplayBuffer& buffer = port->buffers[index];
        ASSERT_MSG(buffer.group_index >= 0, "flip to an unregistered display buffer");
        const BineVoBufferGroup vo_group = ToVoGroup(port->groups[buffer.group_index]);
        if (const auto* render = BinePs4::Render(); render && render->presenter_prepare_frame) {
            frame = render->presenter_prepare_frame(&vo_group, buffer.address_left);
        }
    }
    EnqueuePreparedFlipRequest(port, index, flip_arg, at_eop, frame);
}

bool Display::TakeRequest(Request& request) {
    std::scoped_lock lock{request_mutex};
    if (requests.empty()) {
        return false;
    }
    request = requests.front();
    requests.pop();
    return true;
}

void Display::RunPresenter(std::function<void()> work, bool only_if_idle) {
    if (!separate_present) {
        work();
        return;
    }
    {
        std::scoped_lock lock{present_mutex};
        if (only_if_idle && (present_busy || !present_work.empty())) {
            return; // frames are queued: a blank one adds nothing
        }
        present_work.push_back(std::move(work));
    }
    present_cv.notify_one();
}

void Display::PresentThread(std::stop_token stop) {
    BinePs4::SetCurrentThreadName("bb:Present");
    while (true) {
        std::function<void()> work;
        {
            std::unique_lock lock{present_mutex};
            present_busy = false;
            if (!present_cv.wait(lock, stop, [this] { return !present_work.empty(); })) {
                return;
            }
            work = std::move(present_work.front());
            present_work.pop_front();
            present_busy = true;
        }
        work();
    }
}

void Display::Flip(const Request& request, std::chrono::steady_clock::time_point flip_now) {
    // The game shows its world (a frame of BB_PAD_WORLD_DRAWS draws or more, 150): the clock of pad
    // recordings runs (bbgpu_world_active), loading screens and the title do not count.
    {
        if (!has_last_world_flip_) {
            last_world_flip_tp_ = flip_now;
            has_last_world_flip_ = true;
        }
        const u64 draws = BinePs4::Stats::LoadU64(BINE_STAT_DRAWS);
        const bool world = draws - last_world_draws_ >= world_draws_threshold_;
        if (world) {
            world_us.fetch_add(
                u64(std::chrono::duration_cast<std::chrono::microseconds>(flip_now - last_world_flip_tp_)
                        .count()),
                std::memory_order_relaxed);
        }
        last_world_flip_tp_ = flip_now;
        world_active.store(world, std::memory_order_relaxed);
        last_world_draws_ = draws;
    }
    BinePs4::Timeline::Note(BinePs4::Timeline::FlipProcessed, ++flip_timeline_seq_);
    if (const auto* t = BinePs4::Telemetry(); t && t->sections_frame_end) {
        t->sections_frame_end(BinePs4::Host::TscFrequency());
    }
    Port* port = request.port;
    const bool hdr = port->is_hdr.load(std::memory_order_relaxed);
    RunPresenter([frame = request.frame, hdr] {
        if (const auto* r = BinePs4::Render()) {
            if (r->presenter_set_hdr) {
                r->presenter_set_hdr(hdr ? 1 : 0);
            }
            if (r->presenter_present) {
                r->presenter_present(frame, 0, 1);
            }
        }
    });
    const auto* render = BinePs4::Render();
    if (render && render->frame_capture_on_flip) {
        render->frame_capture_on_flip(
            nullptr, request.index >= 0 ? port->buffers[request.index].address_left : 0);
    }
    if (frame_stats_enabled_) {
        OnFlipStats();
    }
    // BB_HONEST_FLIPS=1 (an experiment): the flip completes once the GPU has finished the frame,
    // as on the console (a vblank after the frame's commands end), instead of when it is queued.
    if (honest_flips_ && render && render->presenter_wait_rendered) {
        render->presenter_wait_rendered(request.frame);
    }
    const auto completion_now =
        (!separate_present || honest_flips_) ? std::chrono::steady_clock::now() : flip_now;

    // Sample process_time and TSC outside status_mutex so guest status polls do not contend on
    // clock_gettime / lfence+rdtsc.
    const u64 flip_pt = Libraries::Kernel::sceKernelGetProcessTime();
    const u64 flip_tsc = Libraries::Kernel::sceKernelReadTsc();

    std::array<s64, 8> inline_flip_queues{};
    std::size_t inline_flip_count = 0;
    std::vector<s64> overflow_flip_queues;
    {
        std::scoped_lock lock{port->status_mutex};
        FlipStatus& status = port->flip_status;
        status.count++;
        status.process_time = flip_pt;
        status.tsc = flip_tsc;
        status.flip_arg = request.flip_arg;
        status.current_buffer = request.index;
        if (request.eop) {
            --status.gc_queue_num;
        }
        --status.flip_pending_num;
        const std::size_t n = port->flip_queues.size();
        if (n <= inline_flip_queues.size()) {
            for (std::size_t i = 0; i < n; ++i) {
                inline_flip_queues[i] = port->flip_queues[i];
            }
            inline_flip_count = n;
        } else {
            overflow_flip_queues = port->flip_queues;
        }
    }
    if (!overflow_flip_queues.empty()) {
        TriggerEvents(overflow_flip_queues, InternalEvent::Flip, u64(request.flip_arg));
    } else {
        for (std::size_t i = 0; i < inline_flip_count; ++i) {
            TriggerEventHandle(inline_flip_queues[i], InternalEvent::Flip, u64(request.flip_arg));
        }
    }

    // The buffer shown before is free again; under BB_VBLANK_DEADLINE_WAIT=1 also materialize
    // vblank_status in the same critical section so vblank counters stay exact on every Flip.
    if (deadline_wait_ || port->prev_index != -1) {
        bool notify_label = false;
        {
            std::scoped_lock lock{port->vblank_mutex};
            if (deadline_wait_) {
                MaterializeVblankTicksLocked(*port, completion_now);
            }
            if (port->prev_index != -1) {
                u32& ahead = port->released_ahead[port->prev_index];
                if (ahead != 0) {
                    --ahead; // given back when its flip was queued
                } else {
                    __atomic_store_n(&port->buffer_labels[port->prev_index], 0ull,
                                     __ATOMIC_RELEASE);
                    notify_label = true;
                }
            }
        }
        if (notify_label) {
            port->label_cv.notify_all();
            WakeDeferredFlips();
        }
    }
    port->prev_index = request.index;
}

void Display::DrawBlankFrame() {
    RunPresenter(
        [] {
            if (const auto* r = BinePs4::Render()) {
                void* frame =
                    r->presenter_prepare_blank_frame ? r->presenter_prepare_blank_frame(1) : nullptr;
                if (r->presenter_present) {
                    r->presenter_present(frame, 0, 0);
                }
            }
        },
        true);
}

void Display::VblankThread(std::stop_token stop) {
    const u32 vblank_hz = std::max(1u, BinePs4::GetVblankFrequency());
    const std::chrono::nanoseconds vblank_period(1'000'000'000 / vblank_hz);
    BinePs4::SetCurrentThreadName("bb:Vblank");
    BinePs4::AccurateTimer timer{vblank_period};

    // A frame limit (BB_FPS_LIMIT, or the one set while the game runs: BbFrameRate::SetLimit): a
    // flip waits for its slot, one period after the slot before. A late flip moves the slots
    // (BB_PACE_CATCHUP=1: they advance by one period and may lag one behind, so a late frame was
    // followed by an early one: 48 ms then 18 ms at 30 FPS, a saw in the frame time graph).
    const u32 frame_limit = BinePs4::GetFrameLimit();
    const bool catch_up = pace_catchup_;
    const auto period_now = [&] {
        const int live = BbFrameRate::Limit();
        const u32 fps = live > 0 ? u32(std::clamp(live, 30, 480)) : frame_limit;
        return fps ? std::chrono::nanoseconds(1'000'000'000 / fps) : std::chrono::nanoseconds(0);
    };
    auto next_flip = std::chrono::steady_clock::now();
    std::printf("VideoOut: vblank %u Hz, frame limit %u FPS\n", vblank_hz, frame_limit);
    // With decouple_flip_, a frame limit, or the uncapped presets, a flip is shown as soon as it
    // arrives (and its slot allows), between vblanks, instead of at the next vblank.
    const auto immediate_flips = [&] {
        return decouple_flip_ || frame_limit != 0 || BbFrameRate::Limit() > 0 ||
               BinePs4::IsUncappedVblank();
    };
    const auto flip = [&](const Request& request, std::chrono::steady_clock::time_point now) {
        if (const auto frame_period = period_now(); frame_period.count()) {
            next_flip = catch_up ? std::max(next_flip + frame_period, now - frame_period)
                                 : std::max(next_flip, now) + frame_period;
        }
        Flip(request, now);
    };

    Port& port = main_port;
    u64 local_wakeups = 0;
    while (!stop.stop_requested()) {
        vblank_wakeups_.store(++local_wakeups, std::memory_order_relaxed);
        timer.Start();
        const auto tick_deadline = std::chrono::steady_clock::now() + vblank_period;
        const auto now = std::chrono::steady_clock::now();
        const int flip_rate = std::max(0, port.flip_rate.load(std::memory_order_relaxed));
        if ((!period_now().count() || now >= next_flip) &&
            port.vblank_status.count % u64(flip_rate + 1) == 0) {
            Request request;
            if (TakeRequest(request)) {
                flip(request, now);
            } else if (timer.GetTotalWait().count() < 0 &&
                       !port.is_open.load(std::memory_order_relaxed)) {
                DrawBlankFrame(); // nothing opened the display yet
            }
        }
        {
            // sceVideoOutGetVblankStatus reads it concurrently.
            std::scoped_lock lock{port.vblank_mutex};
            TriggerEvents(port.vblank_queues, InternalEvent::Vblank, port.vblank_status.count);
            port.vblank_status.count++;
            port.vblank_status.process_time = Libraries::Kernel::sceKernelGetProcessTime();
            port.vblank_status.tsc = Libraries::Kernel::sceKernelReadTsc();
            port.vblank_cv.notify_all();
        }
        if (!immediate_flips() || port.flip_rate.load(std::memory_order_relaxed) != 0) {
            timer.End();
            continue;
        }
        // Until the next vblank: flips as they come.
        while (!stop.stop_requested() && !stop_requested_.load(std::memory_order_relaxed)) {
            if (std::chrono::steady_clock::now() >= tick_deadline) {
                break;
            }
            {
                std::unique_lock lock{request_mutex};
                const u64 epoch_snapshot = state_epoch_;
                if (!BinePs4::WaitUntil(request_cv, lock, tick_deadline, [&] {
                        return stop.stop_requested() ||
                               stop_requested_.load(std::memory_order_relaxed) ||
                               state_epoch_ != epoch_snapshot || !requests.empty();
                    })) {
                    break;
                }
            }
            if (stop.stop_requested() || stop_requested_.load(std::memory_order_relaxed) ||
                !immediate_flips() || port.flip_rate.load(std::memory_order_acquire) != 0) {
                break;
            }
            vblank_wakeups_.store(++local_wakeups, std::memory_order_relaxed);
            if (std::chrono::steady_clock::now() < next_flip) {
                if (next_flip >= tick_deadline) {
                    break;
                }
                BinePs4::SleepUntil(next_flip);
            }
            Request request;
            if (TakeRequest(request)) {
                flip(request, std::chrono::steady_clock::now());
            }
        }
        BinePs4::SleepUntil(tick_deadline);
    }
}

void Display::VblankThreadDeadlineWait(std::stop_token stop) {
    const u32 vblank_hz = std::max(1u, BinePs4::GetVblankFrequency());
    const u64 vblank_period_ns = std::max<u64>(1ull, 1'000'000'000ull / vblank_hz);
    const std::chrono::nanoseconds vblank_period(vblank_period_ns);
    // Pre-open blank frames never need to wake at 1000 Hz: cap their cadence to ~60 Hz.
    const std::chrono::nanoseconds blank_period =
        std::max(vblank_period, std::chrono::nanoseconds(16'666'667));
    BinePs4::SetCurrentThreadName("bb:Vblank");

    const u32 frame_limit = BinePs4::GetFrameLimit();
    const bool catch_up = pace_catchup_;
    const bool uncapped_vblank = BinePs4::IsUncappedVblank();
    std::printf("VideoOut: vblank %u Hz, frame limit %u FPS\n", vblank_hz, frame_limit);

    std::stop_callback on_stop(stop, [this] {
        {
            std::scoped_lock lock{request_mutex};
            stop_requested_.store(true, std::memory_order_release);
            ++state_epoch_;
        }
        request_cv.notify_all();
        main_port.vblank_cv.notify_all();
    });

    Port& port = main_port;
    auto next_flip = std::chrono::steady_clock::time_point::min();
    auto last_flip_tp = std::chrono::steady_clock::time_point{};
    std::chrono::nanoseconds last_frame_period{0};
    bool has_flipped = false;
    bool has_vblank_flipped = false;
    u64 last_vblank_flip_tick = 0;
    u64 seen_phase_epoch = 0;
    std::chrono::steady_clock::time_point base_tp{};
    std::chrono::steady_clock::time_point anchor_tp{};
    {
        std::scoped_lock lock{port.vblank_mutex};
        base_tp = port.vblank_base_tp;
        anchor_tp = port.vblank_anchor_tp;
        seen_phase_epoch = port.vblank_phase_epoch;
    }
    auto next_blank_tp = std::chrono::steady_clock::now() + blank_period;
    u64 local_wakeups = 0;

    const auto compute_frame_period = [&](int live) noexcept {
        const u32 fps = live > 0 ? u32(std::clamp(live, 30, 480)) : frame_limit;
        return fps ? std::chrono::nanoseconds(1'000'000'000 / fps) : std::chrono::nanoseconds(0);
    };
    const auto advance_flip_slot = [&](std::chrono::steady_clock::time_point now,
                                       std::chrono::nanoseconds frame_period) noexcept {
        if (frame_period.count()) {
            next_flip = catch_up ? std::max(next_flip + frame_period, now - frame_period)
                                 : std::max(next_flip, now) + frame_period;
        }
        last_flip_tp = now;
        has_flipped = true;
    };
    const auto compute_vblank_flip_target =
        [&](std::chrono::steady_clock::time_point queued_at, int flip_rate,
            u64& out_target_tick) noexcept -> std::chrono::steady_clock::time_point {
        const u64 divisor = static_cast<u64>(std::max(0, flip_rate) + 1);
        u64 min_tick = 0;
        if (queued_at > base_tp) {
            const u64 ns_from_base = static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(queued_at - base_tp).count());
            min_tick = (ns_from_base + vblank_period_ns - 1ull) / vblank_period_ns;
        }
        if (has_vblank_flipped) {
            min_tick = std::max<u64>(min_tick, last_vblank_flip_tick + u64{1});
        }
        const u64 target_tick = ((min_tick + divisor - 1ull) / divisor) * divisor;
        out_target_tick = target_tick;
        return base_tp + std::chrono::nanoseconds(target_tick * vblank_period_ns);
    };

    while (!stop.stop_requested() && !stop_requested_.load(std::memory_order_relaxed)) {
        auto now = std::chrono::steady_clock::now();
        int live_limit = BbFrameRate::Limit();
        auto frame_period = compute_frame_period(live_limit);
        if (frame_period != last_frame_period) {
            last_frame_period = frame_period;
            if (frame_period.count() == 0) {
                next_flip = std::chrono::steady_clock::time_point::min();
            } else if (has_flipped) {
                next_flip = last_flip_tp + frame_period;
            } else {
                next_flip = now;
            }
        }

        const bool imm_flips =
            decouple_flip_ || (frame_limit != 0) || (live_limit > 0) || uncapped_vblank;
        const int flip_rate = std::max(0, port.flip_rate.load(std::memory_order_acquire));
        const bool vblank_observed =
            port.has_vblank_equeue_listeners.load(std::memory_order_acquire) ||
            (port.vblank_waiters_active.load(std::memory_order_acquire) > 0);
        const bool need_vblank_phase = vblank_observed || !imm_flips || (flip_rate != 0);

        if (need_vblank_phase) {
            std::scoped_lock lock{port.vblank_mutex};
            MaterializeVblankTicksLocked(port, now);
            base_tp = port.vblank_base_tp;
            anchor_tp = port.vblank_anchor_tp;
            if (port.vblank_phase_epoch != seen_phase_epoch) {
                seen_phase_epoch = port.vblank_phase_epoch;
                has_vblank_flipped = false;
                last_vblank_flip_tick = 0;
                next_blank_tp = now + blank_period;
            }
        }

        if (imm_flips && flip_rate == 0) {
            // Immediate / frame-paced path: drain ready flips as soon as their slot allows
            // without aligning to 1-ms vblank boundaries.
            while (!stop.stop_requested()) {
                if (frame_period.count() && now < next_flip) {
                    break;
                }
                Request request;
                if (!TakeRequest(request)) {
                    break;
                }
                advance_flip_slot(now, frame_period);
                Flip(request, now);
                now = std::chrono::steady_clock::now();

                // Re-check live knobs in case SetLimit / SetFlipRate / vblank observer changed
                // while Flip() was running.
                const int new_live = BbFrameRate::Limit();
                if (new_live != live_limit ||
                    port.flip_rate.load(std::memory_order_acquire) != 0 ||
                    port.has_vblank_equeue_listeners.load(std::memory_order_acquire) ||
                    port.vblank_waiters_active.load(std::memory_order_acquire) > 0) {
                    break;
                }
            }
        } else {
            // Vblank-aligned or flip_rate-divided path.
            std::chrono::steady_clock::time_point front_queued_at{};
            bool has_front = false;
            {
                std::scoped_lock lock{request_mutex};
                if (!requests.empty()) {
                    front_queued_at = requests.front().queued_at;
                    has_front = true;
                }
            }
            if (has_front) {
                u64 target_tick = 0;
                const auto target_tp =
                    compute_vblank_flip_target(front_queued_at, flip_rate, target_tick);
                const auto ready_tp =
                    frame_period.count() ? std::max(target_tp, next_flip) : target_tp;
                if (now >= ready_tp) {
                    Request request;
                    if (TakeRequest(request)) {
                        const u64 divisor = static_cast<u64>(flip_rate + 1);
                        const u64 cur_tick =
                            now > base_tp
                                ? static_cast<u64>(
                                      std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          now - base_tp)
                                          .count()) /
                                      vblank_period_ns
                                : 0ull;
                        last_vblank_flip_tick = (std::max(target_tick, cur_tick) / divisor) * divisor;
                        has_vblank_flipped = true;
                        advance_flip_slot(now, frame_period);
                        Flip(request, now);
                        now = std::chrono::steady_clock::now();
                        continue;
                    }
                }
            }
        }

        if (!port.is_open.load(std::memory_order_acquire) && now >= next_blank_tp) {
            bool empty = false;
            {
                std::scoped_lock lock{request_mutex};
                empty = requests.empty();
            }
            if (empty) {
                DrawBlankFrame();
            }
            now = std::chrono::steady_clock::now();
            next_blank_tp = now + blank_period;
        }

        // Block on request_cv until the single earliest concrete deadline (or indefinitely when
        // open, idle, and unobserved) — zero 200-us active yield loop.
        {
            std::unique_lock lock{request_mutex};
            if (stop.stop_requested() || stop_requested_.load(std::memory_order_relaxed)) {
                break;
            }
            const u64 epoch_snapshot = state_epoch_;
            const int cur_live_limit = BbFrameRate::Limit();
            const int cur_flip_rate = std::max(0, port.flip_rate.load(std::memory_order_acquire));
            const bool cur_observed =
                port.has_vblank_equeue_listeners.load(std::memory_order_acquire) ||
                (port.vblank_waiters_active.load(std::memory_order_acquire) > 0);
            const bool cur_open = port.is_open.load(std::memory_order_acquire);

            if (cur_live_limit != live_limit || cur_flip_rate != flip_rate) {
                continue;
            }
            if ((cur_observed || !imm_flips || cur_flip_rate != 0) && !need_vblank_phase) {
                continue;
            }

            now = std::chrono::steady_clock::now();
            const bool has_req = !requests.empty();
            bool has_deadline = false;
            auto deadline = std::chrono::steady_clock::time_point::max();
            const auto consider = [&](std::chrono::steady_clock::time_point tp) noexcept {
                if (!has_deadline || tp < deadline) {
                    deadline = tp;
                    has_deadline = true;
                }
            };

            if (has_req) {
                if (imm_flips && cur_flip_rate == 0) {
                    if (!frame_period.count() || now >= next_flip) {
                        continue;
                    }
                    consider(next_flip);
                } else {
                    u64 target_tick = 0;
                    const auto target_tp = compute_vblank_flip_target(
                        requests.front().queued_at, cur_flip_rate, target_tick);
                    const auto req_deadline =
                        frame_period.count() ? std::max(target_tp, next_flip) : target_tp;
                    if (now >= req_deadline) {
                        continue;
                    }
                    consider(req_deadline);
                }
            }

            if (cur_observed) {
                const auto next_vblank_tp = anchor_tp + vblank_period;
                if (now >= next_vblank_tp) {
                    continue;
                }
                consider(next_vblank_tp);
            }

            if (!cur_open) {
                if (now >= next_blank_tp) {
                    continue;
                }
                consider(next_blank_tp);
            }

            if (!has_deadline) {
                request_cv.wait(lock, [&] {
                    return stop_requested_.load(std::memory_order_relaxed) ||
                           state_epoch_ != epoch_snapshot ||
                           !requests.empty();
                });
            } else {
                const bool wake_on_new_request = !has_req;
                request_cv.wait_until(lock, deadline, [&] {
                    return stop_requested_.load(std::memory_order_relaxed) ||
                           state_epoch_ != epoch_snapshot ||
                           (wake_on_new_request && !requests.empty());
                });
            }
        }
        vblank_wakeups_.store(++local_wakeups, std::memory_order_relaxed);
    }
}

} // namespace BbVideoOut

/// The game shows its world (a frame of BB_PAD_WORLD_DRAWS draws or more): runtime_pad.c times
/// recordings and replays by it, so loading screens of any length do not shift them.
extern "C" int bbgpu_world_active(void) {
    return BbVideoOut::world_active.load(std::memory_order_relaxed) ? 1 : 0;
}

extern "C" unsigned long long bbgpu_world_us(void) {
    return BbVideoOut::world_us.load(std::memory_order_relaxed);
}
