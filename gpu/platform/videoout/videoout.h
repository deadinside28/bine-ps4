// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: libSceVideoOut, the display: display buffers the game registers, flips (now, or at the
// end of a GPU frame), vblank and flip events, and the statuses games poll. One port (the main
// display, handle 1).
#pragma once

#include "platform/ps4_common.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <vector>

namespace BbVideoOut {

class Display;

inline constexpr std::size_t MaxDisplayBufferGroups = 4;
inline constexpr std::size_t MaxDisplayBuffers = 16;

enum class PixelFormat : u32 {
    Unknown,
    A16R16G16B16Float = 0xC1060000,
    A8R8G8B8Srgb = 0x80000000,
    A2R10G10B10Srgb = 0x88000000,
    A8B8G8R8Srgb = 0x80002200,
    A2R10G10B10 = 0x88060000,
    A2R10G10B10Bt2020Pq = 0x88740000,
};

enum class TilingMode : s32 {
    Linear = 1,
    Tile = 0,
};

/// SceVideoOutBufferAttribute.
struct BufferAttribute {
    PixelFormat pixel_format = PixelFormat::Unknown;
    TilingMode tiling_mode = TilingMode::Tile;
    s32 aspect_ratio = 0;
    u32 width = 0;
    u32 height = 0;
    u32 pitch_in_pixel = 0;
    u32 option = 0;
    u32 reserved0 = 0;
    u64 reserved1 = 0;
};

/// Display buffers registered together share an attribute.
struct BufferAttributeGroup {
    bool is_occupied = false;
    BufferAttribute attrib{};
};

struct DisplayBuffer {
    s32 group_index = -1;
    uintptr_t address_left = 0;
    uintptr_t address_right = 0;
};

/// SceVideoOutFlipStatus.
struct FlipStatus {
    u64 count{};
    u64 process_time{};
    u64 tsc{};
    s64 flip_arg{-1};
    u64 submit_tsc{};
    u64 reserved0{};
    s32 gc_queue_num{};     ///< flips waiting for the end of a GPU frame
    s32 flip_pending_num{}; ///< flips not shown yet
    s32 current_buffer{-1};
    u32 reserved1{};
};

/// SceVideoOutResolutionStatus.
struct ResolutionStatus {
    s32 full_width = 1280;
    s32 full_height = 720;
    s32 pane_width = 1280;
    s32 pane_height = 720;
    u64 refresh_rate = 3; // 59.94 Hz
    float screen_size_in_inch = 50;
    u16 flags = 0;
    u16 reserved0 = 0;
    u32 reserved1[3] = {};
};

/// SceVideoOutVblankStatus.
struct VblankStatus {
    u64 count = 0;
    u64 process_time = 0;
    u64 tsc = 0;
    u64 reserved = 0;
    u8 flags = 0;
    u8 pad[7] = {};
};

/// Event idents in the kernel queues (sceVideoOutGetEventId maps them to the public ones).
enum class InternalEvent : u64 {
    Flip = 0x6,
    Vblank = 0x7,
    SetMode = 0x51,
    Position = 0x58,
    PreVblankStart = 0x59,
    SysVblank = 0x63,
};

struct DeferredFlipWakeState {
    std::mutex mutex;
    std::condition_variable_any cv;
};

/// The main display.
struct Port {
    ResolutionStatus resolution;
    std::array<DisplayBuffer, MaxDisplayBuffers> buffers;
    /// One label per buffer: 1 while a flip to it is queued (the GPU waits on it to draw again).
    std::array<u64, MaxDisplayBuffers> buffer_labels{};
    std::array<BufferAttributeGroup, MaxDisplayBufferGroups> groups{};
    FlipStatus flip_status;
    VblankStatus vblank_status;
    std::vector<s64> flip_queues;   ///< event queues with a flip event (protected by status_mutex)
    std::vector<s64> vblank_queues; ///< event queues with a vblank event (protected by vblank_mutex)
    std::mutex vblank_mutex;        ///< vblank status, vblank phase anchor, labels' waiters
    std::mutex status_mutex;        ///< flip status, flip queues, attributes
    std::condition_variable label_cv;
    std::condition_variable vblank_cv;
    std::atomic<int> flip_rate{0}; ///< show a flip every (flip_rate + 1) vblanks
    int prev_index = -1;
    /// Buffers given back to the game when the flip after theirs was queued (Display::QueueFlip,
    /// BB_FLIP_AHEAD), per buffer: the release when that flip is shown is skipped.
    std::array<u32, MaxDisplayBuffers> released_ahead{};
    int last_queued = -1; ///< the buffer of the last flip queued (-1: a blank one or none)
    std::atomic<bool> is_open{false};
    std::atomic<bool> is_hdr{false};
    std::atomic<u64> open_generation{0};
    std::array<std::atomic<u64>, MaxDisplayBuffers> buffer_generations{};
    DeferredFlipWakeState* defer_wake = nullptr;

    /// Monotonic drift-free vblank phase state (BB_VBLANK_DEADLINE_WAIT=1, under vblank_mutex).
    std::chrono::steady_clock::time_point vblank_base_tp{};
    std::chrono::steady_clock::time_point vblank_anchor_tp{};
    u64 vblank_base_count = 0;
    u64 vblank_total_ticks = 0;
    u64 vblank_period_ns = 16'666'666ull;
    u64 vblank_tsc_hz = 1'000'000'000ull;
    u32 vblank_waiters = 0;
    u64 vblank_phase_epoch = 0;

    /// Lock-free observer mirrors read by VblankThread under request_mutex.
    std::atomic<bool> has_vblank_equeue_listeners{false};
    std::atomic<u32> vblank_waiters_active{0};

    /// `address` is one of the buffer labels (the command processor sleeps on those).
    bool IsVoLabel(const u64* bine_address) const {
        return bine_address >= &buffer_labels[0] && bine_address <= &buffer_labels[MaxDisplayBuffers - 1];
    }
    void WaitVoLabel(auto&& bine_ready) {
        std::unique_lock bine_lock{vblank_mutex};
        label_cv.wait(bine_lock, bine_ready);
    }
    void SignalVoLabel() {
        {
            std::scoped_lock bine_lock{vblank_mutex};
            label_cv.notify_one();
        }
        if (defer_wake) {
            std::scoped_lock bine_wakeLock{defer_wake->mutex};
            defer_wake->cv.notify_all();
        }
    }
};

[[nodiscard]] bool VoFlipDeferLabelWaitEnabled() noexcept;
void NotifyVoLabelWritten(u64 bine_address, u32 bine_bytes) noexcept;

/// The address of the 16 buffer labels (returns 16, the count, as the console does).
s32 PS4_SYSV_ABI sceVideoOutGetBufferLabelAddress(s32 bine_handle, uintptr_t* bine_labelAddr);
/// Queues a flip that happens at the end of the GPU frame (the flip interrupt); Gnm calls it
/// for sceGnmSubmitAndFlipCommandBuffers.
s32 sceVideoOutSubmitEopFlip(s32 bine_handle, u32 bine_bufId, u32 bine_mode, s64 bine_flipArg, void** bine_unk);

Display* GetDisplay() noexcept;
void ShutdownLib() noexcept;
/// Wakes bb:Vblank when BbFrameRate::SetLimit() updates the live frame-rate limit.
void NotifyFrameLimitChanged() noexcept;
/// Returns the active VideoOut Display instance, or nullptr if uninitialized.
Display* ActiveDisplay() noexcept;
/// Destroys the module-global Display instance cleanly (used by tests and teardown).
void ShutdownVideoOut() noexcept;
void RegisterLib(BinePs4::SymbolsResolver* bine_sym);

} // namespace BbVideoOut
