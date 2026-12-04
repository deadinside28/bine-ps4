// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <utility>

#include "platform/ps4_common.h"
#include "bbport_frame_rate.h"
#include "platform/errors.h"
#include "platform/interrupts.h"
#include "platform/kernel/event_queue.h"
#include "platform/videoout/display.h"
#include "platform/ps4_host_bridge.h"
#include "platform/videoout/videoout.h"

namespace BbVideoOut {

namespace {

std::unique_ptr<Display> display;

constexpr s32 ErrorInvalidValue = s32(0x80290001);
constexpr s32 ErrorInvalidAddress = s32(0x80290002);
constexpr s32 ErrorResourceBusy = s32(0x80290009);
constexpr s32 ErrorInvalidIndex = s32(0x8029000A);
constexpr s32 ErrorInvalidHandle = s32(0x8029000B);
constexpr s32 ErrorInvalidEventQueue = s32(0x8029000C);
constexpr s32 ErrorInvalidEvent = s32(0x8029000D);
constexpr s32 ErrorFlipQueueFull = s32(0x80290012);

constexpr int BusTypeMain = 0;
constexpr u64 CapabilityBt2020Pq = 0x80;
constexpr u8 ColorimetryBt2020Pq = 12;
constexpr u8 ColorimetryAny = 0xFF;

/// The public event ids sceVideoOutGetEventId reports.
enum class EventId : s32 { Flip = 0, Vblank = 1, PreVblankStart = 2, SetMode = 8, Position = 12 };

using BbKernel::Event;

Port* OpenPort(s32 handle) {
    Port* port = display->GetPort(handle);
    return port && port->is_open.load(std::memory_order_acquire) ? port : nullptr;
}

s32 AddEvent(s64 eq, s32 handle, void* udata, InternalEvent ident, bool vblank) {
    Port* port = display->GetPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    auto* queue = BbKernel::FindQueue(eq);
    if (!queue) {
        return ErrorInvalidEventQueue;
    }
    Event event{};
    event.ident = u64(ident);
    event.filter = Event::VideoOut;
    event.flags = Event::Add;
    event.udata = udata;
    queue->Add(event);
    if (vblank) {
        bool became_non_empty = false;
        {
            std::scoped_lock lock{port->vblank_mutex};
            if (display->IsDeadlineWaitEnabled()) {
                display->MaterializeVblankTicksLocked(*port, std::chrono::steady_clock::now());
            }
            became_non_empty = port->vblank_queues.empty();
            if (std::ranges::find(port->vblank_queues, eq) == port->vblank_queues.end()) {
                port->vblank_queues.push_back(eq);
            }
            port->has_vblank_equeue_listeners.store(!port->vblank_queues.empty(),
                                                    std::memory_order_release);
        }
        if (became_non_empty && display->IsDeadlineWaitEnabled()) {
            display->NotifyVblankStateChanged();
        }
    } else {
        std::scoped_lock lock{port->status_mutex};
        if (std::ranges::find(port->flip_queues, eq) == port->flip_queues.end()) {
            port->flip_queues.push_back(eq);
        }
    }
    return BbErr::Ok;
}

s32 DeleteEvent(s64 eq, s32 handle, InternalEvent ident, bool vblank) {
    Port* port = display->GetPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    auto* queue = BbKernel::FindQueue(eq);
    if (vblank) {
        bool transitioned_to_empty = false;
        {
            std::scoped_lock lock{port->vblank_mutex};
            if (display->IsDeadlineWaitEnabled()) {
                display->MaterializeVblankTicksLocked(*port, std::chrono::steady_clock::now());
            }
            const bool had_listeners = !port->vblank_queues.empty();
            std::erase(port->vblank_queues, eq);
            const bool now_empty = port->vblank_queues.empty();
            transitioned_to_empty = had_listeners && now_empty;
            port->has_vblank_equeue_listeners.store(!now_empty, std::memory_order_release);
        }
        if (queue) {
            // (shadPS4 removed the event with the port handle as its ident: the event stayed.)
            queue->Remove(u64(ident), Event::VideoOut);
        }
        if (transitioned_to_empty && display->IsDeadlineWaitEnabled()) {
            display->NotifyVblankStateChanged();
        }
    } else {
        {
            std::scoped_lock lock{port->status_mutex};
            std::erase(port->flip_queues, eq);
        }
        if (queue) {
            queue->Remove(u64(ident), Event::VideoOut);
        }
    }
    return queue ? BbErr::Ok : ErrorInvalidEventQueue;
}

void PS4_SYSV_ABI sceVideoOutSetBufferAttribute(BufferAttribute* attribute, PixelFormat format,
                                                u32 tiling_mode, u32 aspect_ratio, u32 width,
                                                u32 height, u32 pitch_in_pixel) {
    *attribute = {};
    attribute->pixel_format = format;
    attribute->tiling_mode = TilingMode(tiling_mode);
    attribute->aspect_ratio = s32(aspect_ratio);
    attribute->width = width;
    attribute->height = height;
    attribute->pitch_in_pixel = pitch_in_pixel;
}

s32 PS4_SYSV_ABI sceVideoOutAddFlipEvent(s64 eq, s32 handle, void* udata) {
    return AddEvent(eq, handle, udata, InternalEvent::Flip, false);
}
s32 PS4_SYSV_ABI sceVideoOutDeleteFlipEvent(s64 eq, s32 handle) {
    return DeleteEvent(eq, handle, InternalEvent::Flip, false);
}
s32 PS4_SYSV_ABI sceVideoOutAddVblankEvent(s64 eq, s32 handle, void* udata) {
    return AddEvent(eq, handle, udata, InternalEvent::Vblank, true);
}
s32 PS4_SYSV_ABI sceVideoOutDeleteVblankEvent(s64 eq, s32 handle) {
    return DeleteEvent(eq, handle, InternalEvent::Vblank, true);
}

s32 PS4_SYSV_ABI sceVideoOutRegisterBuffers(s32 handle, s32 start, void* const* addresses,
                                            s32 count, const BufferAttribute* attribute) {
    if (!addresses || !attribute) {
        return ErrorInvalidAddress;
    }
    Port* port = OpenPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    return display->RegisterBuffers(port, start, addresses, count, attribute);
}

s32 PS4_SYSV_ABI sceVideoOutUnregisterBuffers(s32 handle, s32 group) {
    Port* port = OpenPort(handle);
    return port ? display->UnregisterBuffers(port, group) : ErrorInvalidHandle;
}

s32 PS4_SYSV_ABI sceVideoOutSubmitChangeBufferAttribute(s32 handle, s32 group,
                                                        const BufferAttribute* attribute) {
    Port* port = OpenPort(handle);
    return port ? display->ChangeBufferAttribute(port, group, attribute) : ErrorInvalidHandle;
}

s32 PS4_SYSV_ABI sceVideoOutSetFlipRate(s32 handle, s32 rate) {
    Port* port = display->GetPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    // With the frame rate free (bbport_frame_rate) a frame is shown as soon as it comes; the
    // game asks for every second vblank (30 FPS).
    s32 next_rate = BbFrameRate::Unlocked() ? 0 : rate;
    // BB_FLIP_RATE=n: the rate asked for is replaced (0: every vblank; games without frame rate
    // hooks, e.g. 60 FPS where a game asks for 30).
    if (const char* forced = bb_env("BB_FLIP_RATE"); forced && *forced) {
        next_rate = std::atoi(forced);
        static s32 reported = -1;
        if (std::exchange(reported, rate) != rate) {
            std::printf("VideoOut: flip rate %d asked, %d forced (BB_FLIP_RATE)\n", rate, next_rate);
        }
    }
    if (display->IsDeadlineWaitEnabled()) {
        std::scoped_lock lock{port->vblank_mutex};
        display->MaterializeVblankTicksLocked(*port, std::chrono::steady_clock::now());
    }
    const s32 prev_rate = port->flip_rate.exchange(next_rate, std::memory_order_acq_rel);
    if (prev_rate != next_rate && display->IsDeadlineWaitEnabled()) {
        display->NotifyVblankStateChanged();
    }
    return BbErr::Ok;
}

s32 PS4_SYSV_ABI sceVideoOutIsFlipPending(s32 handle) {
    Port* port = display->GetPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    std::scoped_lock lock{port->status_mutex};
    return port->flip_status.flip_pending_num;
}

s32 PS4_SYSV_ABI sceVideoOutSubmitFlip(s32 handle, s32 index, s32 flip_mode, s64 flip_arg) {
    Port* port = display->GetPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    if (index < -1 || index >= s32(MaxDisplayBuffers) ||
        (index != -1 && port->buffers[index].group_index < 0)) {
        LOG_ERROR(Lib_VideoOut, "flip to display buffer {}: not registered", index);
        return ErrorInvalidIndex;
    }
    if (flip_mode != 1) {
        LOG_WARNING(Lib_VideoOut, "flip mode {}", flip_mode);
    }
    if (const auto* r = BinePs4::Render(); r && r->low_latency_game_frame_end) {
        r->low_latency_game_frame_end(); // the game's thread: its frame is handed over
    }
    return display->SubmitFlip(port, index, flip_arg) ? BbErr::Ok : ErrorFlipQueueFull;
}

s32 PS4_SYSV_ABI sceVideoOutGetEventId(const Event* event) {
    if (!event) {
        return ErrorInvalidAddress;
    }
    if (event->filter != Event::VideoOut) {
        return ErrorInvalidEvent;
    }
    switch (InternalEvent(event->ident)) {
    case InternalEvent::Flip:
        return s32(EventId::Flip);
    case InternalEvent::Vblank:
    case InternalEvent::SysVblank:
        return s32(EventId::Vblank);
    case InternalEvent::PreVblankStart:
        return s32(EventId::PreVblankStart);
    case InternalEvent::SetMode:
        return s32(EventId::SetMode);
    case InternalEvent::Position:
        return s32(EventId::Position);
    default:
        return ErrorInvalidEvent;
    }
}

/// The flip argument (sign-extended from 48 bits for flips) or vblank count.
s32 PS4_SYSV_ABI sceVideoOutGetEventData(const Event* event, s64* data) {
    if (!event || !data) {
        return ErrorInvalidAddress;
    }
    if (event->filter != Event::VideoOut) {
        return ErrorInvalidEvent;
    }
    const u64 value = event->data >> 16;
    const bool negative_flip_arg =
        event->ident == u64(InternalEvent::Flip) && s64(event->data) < 0;
    *data = s64(negative_flip_arg ? value | 0xFFFF'0000'0000'0000ull : value);
    return BbErr::Ok;
}

/// Events of this kind since the last delivery (bits 12-15 of the data).
s32 PS4_SYSV_ABI sceVideoOutGetEventCount(const Event* event) {
    if (!event) {
        return ErrorInvalidAddress;
    }
    if (event->filter != Event::VideoOut) {
        return ErrorInvalidEvent;
    }
    return s32((event->data >> 12) & 0xF);
}

s32 PS4_SYSV_ABI sceVideoOutGetFlipStatus(s32 handle, FlipStatus* status) {
    if (!status) {
        return ErrorInvalidAddress;
    }
    Port* port = display->GetPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    std::scoped_lock lock{port->status_mutex};
    *status = port->flip_status;
    return BbErr::Ok;
}

s32 PS4_SYSV_ABI sceVideoOutGetVblankStatus(s32 handle, VblankStatus* status) {
    if (!status) {
        return ErrorInvalidAddress;
    }
    Port* port = display->GetPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    std::scoped_lock lock{port->vblank_mutex};
    if (display->IsDeadlineWaitEnabled()) {
        display->MaterializeVblankTicksLocked(*port, std::chrono::steady_clock::now());
    }
    *status = port->vblank_status;
    return BbErr::Ok;
}

s32 PS4_SYSV_ABI sceVideoOutGetResolutionStatus(s32 handle, ResolutionStatus* status) {
    Port* port = OpenPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    *status = port->resolution;
    return BbErr::Ok;
}

s32 PS4_SYSV_ABI sceVideoOutOpen(s32 /*user_id*/, s32 bus_type, s32 index, const void* /*param*/) {
    ASSERT_MSG(bus_type == BusTypeMain, "video out bus {}", bus_type);
    if (index != 0) {
        return ErrorInvalidValue;
    }
    const s32 handle = display->Open();
    if (handle < 0) {
        LOG_ERROR(Lib_VideoOut, "the display is open already");
        return ErrorResourceBusy;
    }
    return handle;
}

s32 PS4_SYSV_ABI sceVideoOutClose(s32) {
    display->Close();
    return BbErr::Ok;
}

s32 PS4_SYSV_ABI sceVideoOutWaitVblank(s32 handle) {
    Port* port = display->GetPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    if (!display->IsDeadlineWaitEnabled()) {
        std::unique_lock lock{port->vblank_mutex};
        const u64 count = port->vblank_status.count;
        port->vblank_cv.wait(lock, [&] { return port->vblank_status.count != count; });
        return BbErr::Ok;
    }

    std::unique_lock lock{port->vblank_mutex};
    display->MaterializeVblankTicksLocked(*port, std::chrono::steady_clock::now());
    const u64 count = port->vblank_status.count;
    const u64 phase_epoch = port->vblank_phase_epoch;
    const bool became_observed = (port->vblank_waiters++ == 0);
    port->vblank_waiters_active.store(port->vblank_waiters, std::memory_order_release);
    if (became_observed) {
        // Release vblank_mutex before acquiring request_mutex in NotifyVblankStateChanged so the
        // lock hierarchy (request_mutex -> vblank_mutex) is strictly preserved.
        lock.unlock();
        display->NotifyVblankStateChanged();
        lock.lock();
    }
    bool became_unobserved = false;
    {
        struct WaiterGuard {
            Port* p;
            bool* unobserved;
            ~WaiterGuard() {
                const u32 rem = --p->vblank_waiters;
                p->vblank_waiters_active.store(rem, std::memory_order_release);
                *unobserved = (rem == 0);
            }
        } guard{port, &became_unobserved};
        port->vblank_cv.wait(lock, [&] {
            return port->vblank_status.count != count ||
                   port->vblank_phase_epoch != phase_epoch ||
                   display->IsStopping();
        });
    }
    lock.unlock();
    if (became_unobserved && !display->IsStopping()) {
        display->NotifyVblankStateChanged();
    }
    return BbErr::Ok;
}

struct DeviceCapabilityInfo {
    u64 capability;
};

s32 PS4_SYSV_ABI sceVideoOutGetDeviceCapabilityInfo(s32, DeviceCapabilityInfo* info) {
    // HDR when both the display and the game support it.
    info->capability =
        (BinePs4::Render()->presenter_is_hdr_supported() != 0) && BinePs4::GetPsfSupportHdr()
            ? CapabilityBt2020Pq
            : 0;
    return BbErr::Ok;
}

struct ColorSettings {
    float gamma;
    u32 reserved[3];
};

s32 PS4_SYSV_ABI sceVideoOutColorSettingsSetGamma(ColorSettings* settings, float gamma) {
    if (gamma < 0.1f || gamma > 2.0f) {
        return ErrorInvalidValue;
    }
    settings->gamma = gamma;
    return BbErr::Ok;
}

s32 PS4_SYSV_ABI sceVideoOutAdjustColor(s32 handle, const ColorSettings* settings) {
    if (!settings) {
        return ErrorInvalidAddress;
    }
    if (!display->GetPort(handle)) {
        return ErrorInvalidHandle;
    }
    BinePs4::Render()->presenter_set_gamma(settings->gamma);
    return BbErr::Ok;
}

/// SceVideoOutMode.
struct Mode {
    u32 size;
    u8 encoding;
    u8 range;
    u8 colorimetry;
    u8 depth;
    u64 refresh_rate;
    u64 resolution;
    u8 reserved[8];
};

void PS4_SYSV_ABI sceVideoOutModeSetAny_(Mode* mode, u32 size) {
    std::memset(mode, 0xFF, size);
    mode->size = size;
}

s32 PS4_SYSV_ABI sceVideoOutConfigureOutputMode_(s32 handle, u32 reserved, const Mode* mode,
                                                 const void*, u32, u32) {
    Port* port = display->GetPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    if (reserved != 0) {
        return ErrorInvalidValue;
    }
    switch (mode->colorimetry) {
    case ColorimetryAny:
        port->is_hdr.store(false, std::memory_order_relaxed);
        return BbErr::Ok;
    case ColorimetryBt2020Pq:
        if (BinePs4::GetPsfSupportHdr()) {
            port->is_hdr.store(true, std::memory_order_relaxed);
        }
        return BbErr::Ok;
    default:
        return ErrorInvalidValue;
    }
}

s32 PS4_SYSV_ABI sceVideoOutSetWindowModeMargins(s32, s32, s32) {
    return BbErr::Ok; // no window margins on the PC
}

} // namespace

s32 PS4_SYSV_ABI sceVideoOutGetBufferLabelAddress(s32 handle, uintptr_t* label_addr) {
    if (!label_addr) {
        return ErrorInvalidAddress;
    }
    Port* port = display->GetPort(handle);
    if (!port) {
        return ErrorInvalidHandle;
    }
    *label_addr = reinterpret_cast<uintptr_t>(port->buffer_labels.data());
    return s32(MaxDisplayBuffers);
}

void NotifyVoLabelWritten(u64 address, u32 bytes) noexcept {
    if (!VoFlipDeferLabelWaitEnabled() || !display || bytes == 0) {
        return;
    }
    Port* const port = display->GetPort(1);
    if (!port || !port->is_open.load(std::memory_order_acquire)) {
        return;
    }
    const auto labels_begin = reinterpret_cast<u64>(port->buffer_labels.data());
    const auto labels_end = labels_begin + sizeof(port->buffer_labels);
    const u64 write_end = (bytes > ~u64{0} - address) ? ~u64{0} : (address + bytes);
    if (address < labels_end && write_end > labels_begin) {
        display->WakeDeferredFlips();
    }
}

s32 sceVideoOutSubmitEopFlip(s32 handle, u32 buf_id, u32, s64 flip_arg, void**) {
    Port* port = display ? display->GetPort(handle) : nullptr;
    if (!port) {
        return ErrorInvalidHandle;
    }
    if (VoFlipDeferLabelWaitEnabled()) {
        if (!port->is_open.load(std::memory_order_acquire) || buf_id >= MaxDisplayBuffers) {
            return ErrorInvalidValue;
        }
        const u64 expected_open_gen = port->open_generation.load(std::memory_order_acquire);
        const u64 expected_buf_gen =
            port->buffer_generations[buf_id].load(std::memory_order_acquire);
        BbIrq::Once(BbIrq::Line::GfxFlip,
                    [handle, expected_open_gen, buf_id, expected_buf_gen, flip_arg](BbIrq::Line) {
                        if (display) {
                            display->HandleEopFlipIrq(handle, expected_open_gen, buf_id,
                                                      expected_buf_gen, flip_arg);
                        }
                    });
        if (const auto* render = BinePs4::Render(); render && render->low_latency_game_frame_end) {
            render->low_latency_game_frame_end();
        }
        return BbErr::Ok;
    }
    BbIrq::Once(BbIrq::Line::GfxFlip, [port, buf_id, flip_arg](BbIrq::Line) {
        // The display buffer's label is written by the GPU (end-of-pipe labels): a slow GPU may not
        // have written it yet when the CPU reaches the flip (GTX 1050: "flip interrupt out of
        // order", the game stopped). Waited for a while, then the flip goes on regardless.
        if (port->buffer_labels[buf_id] != 1) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
            while (__atomic_load_n(&port->buffer_labels[buf_id], __ATOMIC_ACQUIRE) != 1 &&
                   std::chrono::steady_clock::now() < until) {
                BinePs4::AccurateSleep(std::chrono::microseconds(100), nullptr, false);
            }
            if (port->buffer_labels[buf_id] != 1) {
                static std::atomic<u32> told{0};
                if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
                    std::printf("VideoOut: flip of buffer %u before its label (%llu): shown anyway\n",
                                buf_id, (unsigned long long)port->buffer_labels[buf_id]);
                }
            }
        }
        const bool queued = display->SubmitFlip(port, s32(buf_id), flip_arg, true);
        ASSERT_MSG(queued, "end-of-pipe flip refused");
    });
    if (const auto* render = BinePs4::Render(); render && render->low_latency_game_frame_end) {
        render->low_latency_game_frame_end(); // the game's thread: its frame is handed over
    }
    return BbErr::Ok;
}

Display* GetDisplay() noexcept {
    return display.get();
}

void ShutdownLib() noexcept {
    display.reset();
}

void NotifyFrameLimitChanged() noexcept {
    Display::NotifyActiveDisplayStateChanged();
}

Display* ActiveDisplay() noexcept {
    return display.get();
}

void ShutdownVideoOut() noexcept {
    display.reset();
}

void RegisterLib(BinePs4::SymbolsResolver* sym) {
    display.reset();
    display = std::make_unique<Display>(BinePs4::GetInternalScreenWidth(),
                                        BinePs4::GetInternalScreenHeight());
    if (!sym) {
        return;
    }
    const auto fn = [](auto* function) { return reinterpret_cast<u64>(function); };
    const std::pair<const char*, u64> exports[] = {
        {"SbU3dwp80lQ", fn(sceVideoOutGetFlipStatus)},
        {"U46NwOiJpys", fn(sceVideoOutSubmitFlip)},
        {"w3BY+tAEiQY", fn(sceVideoOutRegisterBuffers)},
        {"HXzjK9yI30k", fn(sceVideoOutAddFlipEvent)},
        {"Xru92wHJRmg", fn(sceVideoOutAddVblankEvent)},
        {"CBiu4mCE1DA", fn(sceVideoOutSetFlipRate)},
        {"i6-sR91Wt-4", fn(sceVideoOutSetBufferAttribute)},
        {"6kPnj51T62Y", fn(sceVideoOutGetResolutionStatus)},
        {"8XGijEoThE0", fn(sceVideoOutGetResolutionStatus)}, // sceVideoOutSysGetResolutionStatus
        {"Ek+VR4lcJQI", fn(sceVideoOutAddVblankEvent)},      // sceVideoOutSysAddVblankEvent
        {"Up36PTk687E", fn(sceVideoOutOpen)},
        {"zgXifHT9ErY", fn(sceVideoOutIsFlipPending)},
        {"N5KDtkIjjJ4", fn(sceVideoOutUnregisterBuffers)},
        {"OcQybQejHEY", fn(sceVideoOutGetBufferLabelAddress)},
        {"uquVH4-Du78", fn(sceVideoOutClose)},
        {"1FZBKy8HeNU", fn(sceVideoOutGetVblankStatus)},
        {"d1AjT2uZJn0", fn(sceVideoOutGetVblankStatus)},
        {"kGVLc3htQE8", fn(sceVideoOutGetDeviceCapabilityInfo)},
        {"j6RaAUlaLv0", fn(sceVideoOutWaitVblank)},
        {"U2JJtSqNKZI", fn(sceVideoOutGetEventId)},
        {"rWUTcKdkUzQ", fn(sceVideoOutGetEventData)},
        {"Mt4QHHkxkOc", fn(sceVideoOutGetEventCount)},
        {"DYhhWbJSeRg", fn(sceVideoOutColorSettingsSetGamma)},
        {"pv9CI5VC+R0", fn(sceVideoOutAdjustColor)},
        {"-Ozn0F1AFRg", fn(sceVideoOutDeleteFlipEvent)},
        {"oNOQn3knW6s", fn(sceVideoOutDeleteVblankEvent)},
        {"pjkDsgxli6c", fn(sceVideoOutModeSetAny_)},
        {"N1bEoJ4SRw4", fn(sceVideoOutConfigureOutputMode_)},
        {"MTxxrOCeSig", fn(sceVideoOutSetWindowModeMargins)},
        {"IOdgHlCGU-k", fn(sceVideoOutSubmitChangeBufferAttribute)},
    };
    for (const auto& [nid, address] : exports) {
        sym->AddSymbol(nid, "libSceVideoOut", "libSceVideoOut", 0u, address);
    }
}

} // namespace BbVideoOut
