// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
#include "platform/ps4_common.h"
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

void TriggerEvents(const std::vector<s64>& queues, InternalEvent event, u64 payload) {
    for (const s64 handle : queues) {
        if (auto* queue = BbKernel::FindQueue(handle)) {
            // The hint: event id in the low byte, the flip argument or vblank count from bit 16.
            queue->Trigger(u64(event), BbKernel::Event::VideoOut,
                           reinterpret_cast<void*>(u64(event) | (payload << 16)));
        }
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
    separate_present = !bb_env_off("BB_PRESENT_THREAD");
    if (separate_present) {
        present_thread = std::jthread([this](std::stop_token stop) { PresentThread(stop); });
    }
    vblank_thread = std::jthread([this](std::stop_token stop) { VblankThread(stop); });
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
}

s32 Display::Open() {
    {
        std::scoped_lock lock{request_mutex};
        if (main_port.is_open.load(std::memory_order_acquire)) {
            return ErrorResourceBusy;
        }
        main_port.open_generation.fetch_add(1u, std::memory_order_acq_rel);
        main_port.is_open.store(true, std::memory_order_release);
        if (liverpool) {
            liverpool->SetVoPort(&main_port);
        }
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
    {
        std::scoped_lock lock{request_mutex, main_port.status_mutex, main_port.vblank_mutex};
        Port& port = main_port;
        port.is_open.store(false, std::memory_order_release);
        port.open_generation.fetch_add(1u, std::memory_order_acq_rel);
        for (auto& bgen : port.buffer_generations) {
            bgen.fetch_add(1u, std::memory_order_acq_rel);
        }
        port.flip_rate = 0;
        port.prev_index = -1;
        port.last_queued = -1;
        port.released_ahead.fill(0);
        port.buffer_labels.fill(0);
        port.groups = {};
        port.vblank_status = {};
        port.flip_status = {};
        port.buffers.fill({});
        RemoveEvents(port.flip_queues, InternalEvent::Flip);
        RemoveEvents(port.vblank_queues, InternalEvent::Vblank);
        port.label_cv.notify_all();
    }
    WakeDeferredFlips();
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
    for (s32 i = 0; i < count; i++) {
        const auto address = reinterpret_cast<uintptr_t>(addresses[i]);
        port->buffers[start + i] = {group_index, address, 0};
        port->buffer_generations[start + i].fetch_add(1u, std::memory_order_acq_rel);
        if (const auto* render = BinePs4::Render(); render && render->frame_capture_add_display_buffer) {
            render->frame_capture_add_display_buffer(nullptr, address);
        }
        __atomic_store_n(&port->buffer_labels[start + i], 0ull, __ATOMIC_RELEASE);
        port->SignalVoLabel();
        const BineVoBufferGroup vo_group = ToVoGroup(slot);
        if (const auto* render = BinePs4::Render(); render && render->presenter_register_vo_surface) {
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
        status.submit_tsc = Libraries::Kernel::sceKernelReadTsc();
    }
    if (at_eop) {
        QueueFlip(port, index, flip_arg, true);
    } else if (liverpool) {
        // The frame is prepared on the command processor's thread, in order with its work.
        liverpool->SendCommand([=, this] { QueueFlip(port, index, flip_arg, false); });
    } else {
        QueueFlip(port, index, flip_arg, false);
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
    static const u32 ahead_frames = [] {
        const char* env = bb_env("BB_FLIP_AHEAD");
        return env ? u32(std::max(0, std::atoi(env))) : 1u;
    }();
    bool ahead;
    {
        std::scoped_lock lock{request_mutex};
        ahead = index >= 0 && at_eop && requests.size() < ahead_frames;
        requests.push({frame, port, flip_arg, index, at_eop});
    }
    request_cv.notify_one();
    int released = -1;
    {
        std::scoped_lock lock{port->vblank_mutex};
        if (ahead && port->last_queued >= 0 && port->last_queued != index) {
            released = port->last_queued;
            ++port->released_ahead[released];
            __atomic_store_n(&port->buffer_labels[released], 0ull, __ATOMIC_RELEASE);
        }
        port->last_queued = index;
    }
    if (released >= 0) {
        port->label_cv.notify_all();
        WakeDeferredFlips();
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

    static const u32 ahead_frames = [] {
        const char* env = bb_env("BB_FLIP_AHEAD");
        return env ? u32(std::max(0, std::atoi(env))) : 1u;
    }();
    bool ahead = false;
    {
        std::scoped_lock lock{request_mutex, port->status_mutex};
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
        ahead = index >= 0 && at_eop && requests.size() < ahead_frames;
        requests.push({prepared_frame, port, flip_arg, index, at_eop});
    }
    request_cv.notify_one();
    int released = -1;
    {
        std::scoped_lock lock{port->vblank_mutex};
        if (ahead && port->last_queued >= 0 && port->last_queued != index) {
            released = port->last_queued;
            ++port->released_ahead[released];
            __atomic_store_n(&port->buffer_labels[released], 0ull, __ATOMIC_RELEASE);
        }
        port->last_queued = index;
    }
    if (released >= 0) {
        port->label_cv.notify_all();
        WakeDeferredFlips();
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

void Display::Flip(const Request& request) {
    static u64 flips = 0;
    // The game shows its world (a frame of BB_PAD_WORLD_DRAWS draws or more, 150): the clock of pad
    // recordings runs (bbgpu_world_active), loading screens and the title do not count.
    {
        static const u64 world_draws = [] {
            const char* env = bb_env("BB_PAD_WORLD_DRAWS");
            return env && *env ? std::strtoull(env, nullptr, 10) : 150ull;
        }();
        static u64 last_draws = 0;
        static auto last_flip = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        const u64 draws = BinePs4::Stats::LoadU64(BINE_STAT_DRAWS);
        const bool world = draws - last_draws >= world_draws;
        if (world) {
            world_us.fetch_add(u64(std::chrono::duration_cast<std::chrono::microseconds>(now - last_flip).count()),
                               std::memory_order_relaxed);
        }
        last_flip = now;
        world_active.store(world, std::memory_order_relaxed);
        last_draws = draws;
    }
    BinePs4::Timeline::Note(BinePs4::Timeline::FlipProcessed, ++flips);
    if (const auto* t = BinePs4::Telemetry(); t && t->sections_frame_end) {
        t->sections_frame_end(BinePs4::Host::TscFrequency());
    }
    RunPresenter([frame = request.frame, hdr = request.port->is_hdr] {
        if (const auto* render = BinePs4::Render()) {
            if (render->presenter_set_hdr) {
                render->presenter_set_hdr(hdr ? 1 : 0);
            }
            if (render->presenter_present) {
                render->presenter_present(frame, 0, 1);
            }
        }
    });
    Port* port = request.port;
    if (const auto* render = BinePs4::Render(); render && render->frame_capture_on_flip) {
        render->frame_capture_on_flip(
            nullptr, request.index >= 0 ? port->buffers[request.index].address_left : 0);
    }
    if (FrameStatsEnabled()) {
        OnFlipStats();
    }
    // BB_HONEST_FLIPS=1 (an experiment): the flip completes once the GPU has finished the frame,
    // as on the console (a vblank after the frame's commands end), instead of when it is queued.
    static const bool honest_flips = bb_env_on("BB_HONEST_FLIPS");
    if (honest_flips) {
        BinePs4::Render()->presenter_wait_rendered(request.frame);
    }
    {
        std::scoped_lock lock{port->status_mutex};
        FlipStatus& status = port->flip_status;
        status.count++;
        status.process_time = Libraries::Kernel::sceKernelGetProcessTime();
        status.tsc = Libraries::Kernel::sceKernelReadTsc();
        status.flip_arg = request.flip_arg;
        status.current_buffer = request.index;
        if (request.eop) {
            --status.gc_queue_num;
        }
        --status.flip_pending_num;
    }
    TriggerEvents(port->flip_queues, InternalEvent::Flip, u64(request.flip_arg));
    // The buffer shown before is free again.
    if (port->prev_index != -1) {
        {
            std::scoped_lock lock{port->vblank_mutex};
            u32& ahead = port->released_ahead[port->prev_index];
            if (ahead != 0) {
                --ahead; // given back when its flip was queued
            } else {
                __atomic_store_n(&port->buffer_labels[port->prev_index], 0ull, __ATOMIC_RELEASE);
            }
        }
        port->label_cv.notify_all();
    }
    port->prev_index = request.index;
}

void Display::DrawBlankFrame() {
    RunPresenter(
        [] {
            if (const auto* render = BinePs4::Render()) {
                void* frame = render->presenter_prepare_blank_frame
                                  ? render->presenter_prepare_blank_frame(1)
                                  : nullptr;
                if (render->presenter_present) {
                    render->presenter_present(frame, 0, 0);
                }
            }
        },
        true);
}

void Display::VblankThread(std::stop_token stop) {
    const std::chrono::nanoseconds vblank_period(1'000'000'000 / BinePs4::GetVblankFrequency());
    BinePs4::SetCurrentThreadName("bb:Vblank");
    BinePs4::AccurateTimer timer{vblank_period};

    // A frame limit (BB_FPS_LIMIT, or the one set while the game runs: BbFrameRate::SetLimit): a
    // flip waits for its slot, one period after the slot before. A late flip moves the slots
    // (BB_PACE_CATCHUP=1: they advance by one period and may lag one behind, so a late frame was
    // followed by an early one: 48 ms then 18 ms at 30 FPS, a saw in the frame time graph).
    const u32 frame_limit = BinePs4::GetFrameLimit();
    static const bool catch_up = bb_env_on("BB_PACE_CATCHUP");
    const auto period_now = [&] {
        const int live = BbFrameRate::Limit();
        const u32 fps = live > 0 ? u32(std::clamp(live, 30, 480)) : frame_limit;
        return fps ? std::chrono::nanoseconds(1'000'000'000 / fps) : std::chrono::nanoseconds(0);
    };
    auto next_flip = std::chrono::steady_clock::now();
    std::printf("VideoOut: vblank %u Hz, frame limit %u FPS\n",
                BinePs4::GetVblankFrequency(), frame_limit);
    // With a frame limit or the uncapped presets a flip is shown as soon as it arrives (and its
    // slot allows), between vblanks, instead of at the next vblank.
    const auto immediate_flips = [&] {
        return frame_limit != 0 || BbFrameRate::Limit() > 0 || BinePs4::IsUncappedVblank();
    };
    const auto flip = [&](const Request& request, std::chrono::steady_clock::time_point now) {
        if (const auto frame_period = period_now(); frame_period.count()) {
            next_flip = catch_up ? std::max(next_flip + frame_period, now - frame_period)
                                 : std::max(next_flip, now) + frame_period;
        }
        Flip(request);
    };

    Port& port = main_port;
    while (!stop.stop_requested()) {
        timer.Start();
        const auto tick_deadline = std::chrono::steady_clock::now() + vblank_period;
        const auto now = std::chrono::steady_clock::now();
        if ((!period_now().count() || now >= next_flip) &&
            port.vblank_status.count % u64(port.flip_rate + 1) == 0) {
            Request request;
            if (TakeRequest(request)) {
                flip(request, now);
            } else if (timer.GetTotalWait().count() < 0 && !port.is_open) {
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
        if (!immediate_flips() || port.flip_rate != 0) {
            timer.End();
            continue;
        }
        // Until the next vblank: flips as they come.
        while (!stop.stop_requested()) {
            {
                std::unique_lock lock{request_mutex};
                if (!BinePs4::WaitUntil(request_cv, lock, tick_deadline,
                                        [this] { return !requests.empty(); })) {
                    break;
                }
            }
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

} // namespace BbVideoOut

/// The game shows its world (a frame of BB_PAD_WORLD_DRAWS draws or more): runtime_pad.c times
/// recordings and replays by it, so loading screens of any length do not shift them.
extern "C" int bbgpu_world_active(void) {
    return BbVideoOut::world_active.load(std::memory_order_relaxed) ? 1 : 0;
}

extern "C" unsigned long long bbgpu_world_us(void) {
    return BbVideoOut::world_us.load(std::memory_order_relaxed);
}
