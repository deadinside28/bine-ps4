// SPDX-License-Identifier: MPL-2.0
// Wave 9B unit & integration tests:
//   1. Default opt-in =0 rollback and dynamic env-cache toggling for BB_VBLANK_DEADLINE_WAIT
//   2. 1000 Hz + immediate_flips + flip_rate=0 without vblank observers:
//      200 ms run with 8 flips (~40 FPS):
//      - VblankThread wakeups ~ flip count (multi-fold reduction vs ~200 ticks with =0)
//      - Monotonic drift-free count, process_time, and tsc growth proportional to wall time & Hz
//      - Sub-tick repeated GetVblankStatus polling preserves phase without drift
//      - Zero active-spin / yield when queue is idle (verified via thread CPU clock)
//   3. Active sceVideoOutWaitVblank() and active vblank equeue (AddVblankEvent / DeleteVblankEvent):
//      - Phase-accurate tick wakeups, exact event data/count (including coalesced multi-tick count),
//        and automatic return to lazy zero-wakeup mode after unsubscribe
//   4. Dynamic state transitions:
//      - flip_rate 0 -> 1 -> 0
//      - Live BbFrameRate::SetLimit() pacing and immediate wakeup on limit relaxation
//      - Pre-open (!port.is_open) ~60 Hz blank cadence at 1000 Hz + Open -> Close -> Reopen
//      - BB_PRESENT_THREAD=0/1 and BB_HONEST_FLIPS=0/1
//      - Immediate shutdown on stop_requested() (< 10 ms without waiting 16 ms / 33 ms)
//   5. Multithreaded stress test (concurrent SubmitFlip, EOP flip-ahead, GetVblankStatus,
//      WaitVblank, Add/DeleteVblankEvent, SetFlipRate, BbFrameRate::SetLimit): zero deadlocks/races

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <latch>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#include <time.h>
#endif

#include "bbport_frame_rate.h"
#include "platform/interrupts.h"
#include "platform/kernel.h"
#include "platform/kernel/event_queue.h"
#include "platform/ps4_common.h"
#include "platform/ps4_host_bridge.h"
#include "platform/videoout/display.h"
#include "platform/videoout/frame_stats.h"
#include "platform/videoout/videoout.h"
#include "shim/bb_env.h"

// Minimal runtime symbols required by the standalone VideoOut + EventQueue translation units.
namespace BbCp {
class CommandProcessor {};
void RequestGuestWaitFlush() noexcept {}
void* ActiveRasterizer() noexcept {
    return nullptr;
}
} // namespace BbCp

std::unique_ptr<BbCp::CommandProcessor> liverpool;

namespace BbVideoOut {
bool FrameStatsEnabled() {
    return false;
}
void OnFlipStats() {}
} // namespace BbVideoOut

namespace {

using SteadyClock = std::chrono::steady_clock;

struct TestHostState {
    SteadyClock::time_point boot_tp = SteadyClock::now();
    std::atomic<u32> vblank_hz{1000u};
    std::atomic<u32> frame_limit{0u};
    std::atomic<u32> emu_flags{BINE_EMU_FLAG_UNCAPPED_VBLANK};
    std::atomic<u64> tsc_hz{3'000'000'000ull};
    std::atomic<u64> prepared_frames{0};
    std::atomic<u64> prepared_blank_frames{0};
    std::atomic<u64> presented_frames{0};
    std::atomic<u64> presented_blank_frames{0};
    std::atomic<u64> wait_rendered_calls{0};
    std::atomic<u32> wait_rendered_sleep_us{0};

    BineHostSystemOps sys_ops{};
    BineRenderHostOps render_ops{};
    BineGuestMemoryOps mem_ops{};
    BineRuntimeServices runtime_svc{};
    BineCoreApi core_api{};

    void ResetCounters() noexcept {
        prepared_frames.store(0, std::memory_order_relaxed);
        prepared_blank_frames.store(0, std::memory_order_relaxed);
        presented_frames.store(0, std::memory_order_relaxed);
        presented_blank_frames.store(0, std::memory_order_relaxed);
        wait_rendered_calls.store(0, std::memory_order_relaxed);
        wait_rendered_sleep_us.store(0, std::memory_order_relaxed);
    }
};

TestHostState g_host;

u64 HostProcessTimeUs() noexcept {
    const auto now = SteadyClock::now();
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - g_host.boot_tp).count() +
        10'000ull);
}

u64 HostReadTsc() noexcept {
    const auto now = SteadyClock::now();
    const u64 ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - g_host.boot_tp).count() +
        10'000'000ull);
    const u64 hz = g_host.tsc_hz.load(std::memory_order_relaxed);
    return static_cast<u64>((static_cast<unsigned __int128>(ns) * hz) / 1'000'000'000ull);
}

void InitTestHostBridge() {
    g_host.boot_tp = SteadyClock::now();

    g_host.sys_ops = {};
    g_host.sys_ops.struct_size = sizeof(BineHostSystemOps);
    g_host.sys_ops.get_vblank_frequency = +[]() -> uint32_t {
        return g_host.vblank_hz.load(std::memory_order_acquire);
    };
    g_host.sys_ops.get_frame_limit = +[]() -> uint32_t {
        return g_host.frame_limit.load(std::memory_order_acquire);
    };
    g_host.sys_ops.get_internal_width = +[]() -> uint32_t { return 1920u; };
    g_host.sys_ops.get_internal_height = +[]() -> uint32_t { return 1080u; };
    g_host.sys_ops.get_emulator_flags = +[]() -> uint32_t {
        return g_host.emu_flags.load(std::memory_order_acquire);
    };

    g_host.render_ops = {};
    g_host.render_ops.struct_size = sizeof(BineRenderHostOps);
    g_host.render_ops.presenter_register_vo_surface = +[](const BineVoBufferGroup*, uint64_t) {};
    g_host.render_ops.presenter_prepare_frame =
        +[](const BineVoBufferGroup*, uint64_t addr) -> void* {
        const u64 id = g_host.prepared_frames.fetch_add(1, std::memory_order_relaxed) + 1;
        return reinterpret_cast<void*>(static_cast<std::uintptr_t>(addr ^ id));
    };
    g_host.render_ops.presenter_prepare_blank_frame = +[](int) -> void* {
        const u64 id = g_host.prepared_blank_frames.fetch_add(1, std::memory_order_relaxed) + 1;
        return reinterpret_cast<void*>(static_cast<std::uintptr_t>(0xB1A0'0000ull + id));
    };
    g_host.render_ops.presenter_present = +[](void*, int, int count_flip) {
        if (count_flip) {
            g_host.presented_frames.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_host.presented_blank_frames.fetch_add(1, std::memory_order_relaxed);
        }
    };
    g_host.render_ops.presenter_set_hdr = +[](int) {};
    g_host.render_ops.presenter_is_hdr_supported = +[]() -> int { return 0; };
    g_host.render_ops.presenter_set_gamma = +[](float) {};
    g_host.render_ops.presenter_wait_rendered = +[](void*) {
        g_host.wait_rendered_calls.fetch_add(1, std::memory_order_relaxed);
        const u32 us = g_host.wait_rendered_sleep_us.load(std::memory_order_relaxed);
        if (us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(us));
        }
    };
    g_host.render_ops.frame_capture_add_display_buffer = +[](void*, uint64_t) {};
    g_host.render_ops.frame_capture_on_flip = +[](void*, uint64_t) {};
    g_host.render_ops.low_latency_game_frame_start = +[]() {};
    g_host.render_ops.low_latency_game_frame_end = +[]() {};

    g_host.mem_ops = {};
    g_host.mem_ops.struct_size = sizeof(BineGuestMemoryOps);
    g_host.mem_ops.tsc_frequency = +[]() -> uint64_t {
        return g_host.tsc_hz.load(std::memory_order_relaxed);
    };

    g_host.runtime_svc = {};
    g_host.runtime_svc.struct_size = sizeof(BineRuntimeServices);
    g_host.runtime_svc.process_time_us = +[]() -> uint64_t { return HostProcessTimeUs(); };

    g_host.core_api = {};
    g_host.core_api.struct_size = sizeof(BineCoreApi);
    g_host.core_api.abi_version = BINE_FRONTEND_ABI_VERSION;
    g_host.core_api.env_ops = bb_env_bine_ops();
    g_host.core_api.system_ops = &g_host.sys_ops;
    g_host.core_api.render_ops = &g_host.render_ops;

    BinePs4::SetCoreApi(&g_host.core_api);
    BinePs4::RegisterFrontendTables(&g_host.mem_ops, nullptr, nullptr, &g_host.runtime_svc);
}

void SetEnvVar(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value != nullptr) {
        ::setenv(name, value, 1);
    } else {
        ::unsetenv(name);
    }
#endif
    bb_env_invalidate_cache();
}

#ifndef _WIN32
u64 ReadThreadCpuNs(pthread_t thr) {
    clockid_t cid{};
    if (pthread_getcpuclockid(thr, &cid) != 0) {
        return 0;
    }
    timespec ts{};
    if (clock_gettime(cid, &ts) != 0) {
        return 0;
    }
    return static_cast<u64>(ts.tv_sec) * 1'000'000'000ull + static_cast<u64>(ts.tv_nsec);
}
#endif

// Symbol table resolver for invoking the exact PS4_SYSV_ABI VideoOut & Kernel entrypoints.
class TestSymbols : public BinePs4::SymbolsResolver {
public:
    void AddSymbol(const char* nid, const char* library, const char*, u32, u64 address) override {
        symbols[std::string(library) + ":" + nid] = address;
    }

    template <typename Fn>
    Fn Resolve(const char* library, const char* nid) const {
        const auto it = symbols.find(std::string(library) + ":" + nid);
        assert(it != symbols.end());
        return reinterpret_cast<Fn>(it->second);
    }

    std::unordered_map<std::string, u64> symbols;
};

struct GuestApi {
    using OpenFn = s32(PS4_SYSV_ABI*)(s32, s32, s32, const void*);
    using CloseFn = s32(PS4_SYSV_ABI*)(s32);
    using SetBufAttrFn = void(PS4_SYSV_ABI*)(BbVideoOut::BufferAttribute*, BbVideoOut::PixelFormat,
                                             u32, u32, u32, u32, u32);
    using RegBufsFn = s32(PS4_SYSV_ABI*)(s32, s32, void* const*, s32,
                                         const BbVideoOut::BufferAttribute*);
    using SubmitFlipFn = s32(PS4_SYSV_ABI*)(s32, s32, s32, s64);
    using IsFlipPendingFn = s32(PS4_SYSV_ABI*)(s32);
    using GetFlipStatusFn = s32(PS4_SYSV_ABI*)(s32, BbVideoOut::FlipStatus*);
    using GetVblankStatusFn = s32(PS4_SYSV_ABI*)(s32, BbVideoOut::VblankStatus*);
    using WaitVblankFn = s32(PS4_SYSV_ABI*)(s32);
    using AddVblankEventFn = s32(PS4_SYSV_ABI*)(s64, s32, void*);
    using DelVblankEventFn = s32(PS4_SYSV_ABI*)(s64, s32);
    using AddFlipEventFn = s32(PS4_SYSV_ABI*)(s64, s32, void*);
    using DelFlipEventFn = s32(PS4_SYSV_ABI*)(s64, s32);
    using SetFlipRateFn = s32(PS4_SYSV_ABI*)(s32, s32);
    using GetEventIdFn = s32(PS4_SYSV_ABI*)(const BbKernel::Event*);
    using GetEventDataFn = s32(PS4_SYSV_ABI*)(const BbKernel::Event*, s64*);
    using GetEventCountFn = s32(PS4_SYSV_ABI*)(const BbKernel::Event*);

    using CreateEqFn = s32(PS4_SYSV_ABI*)(BbKernel::EqueueHandle*, const char*);
    using DeleteEqFn = s32(PS4_SYSV_ABI*)(BbKernel::EqueueHandle);
    using WaitEqFn = s32(PS4_SYSV_ABI*)(BbKernel::EqueueHandle, BbKernel::Event*, int, int*,
                                        u32*);

    OpenFn vo_open{};
    CloseFn vo_close{};
    SetBufAttrFn vo_set_attr{};
    RegBufsFn vo_reg_bufs{};
    SubmitFlipFn vo_submit_flip{};
    IsFlipPendingFn vo_is_flip_pending{};
    GetFlipStatusFn vo_get_flip_status{};
    GetVblankStatusFn vo_get_vblank_status{};
    WaitVblankFn vo_wait_vblank{};
    AddVblankEventFn vo_add_vblank_ev{};
    DelVblankEventFn vo_del_vblank_ev{};
    AddFlipEventFn vo_add_flip_ev{};
    DelFlipEventFn vo_del_flip_ev{};
    SetFlipRateFn vo_set_flip_rate{};
    GetEventIdFn vo_get_ev_id{};
    GetEventDataFn vo_get_ev_data{};
    GetEventCountFn vo_get_ev_count{};

    CreateEqFn eq_create{};
    DeleteEqFn eq_delete{};
    WaitEqFn eq_wait{};

    void Init() {
        TestSymbols sym;
        BbKernel::RegisterEventQueue(&sym);
        BbVideoOut::RegisterLib(&sym);

        vo_open = sym.Resolve<OpenFn>("libSceVideoOut", "Up36PTk687E");
        vo_close = sym.Resolve<CloseFn>("libSceVideoOut", "uquVH4-Du78");
        vo_set_attr = sym.Resolve<SetBufAttrFn>("libSceVideoOut", "i6-sR91Wt-4");
        vo_reg_bufs = sym.Resolve<RegBufsFn>("libSceVideoOut", "w3BY+tAEiQY");
        vo_submit_flip = sym.Resolve<SubmitFlipFn>("libSceVideoOut", "U46NwOiJpys");
        vo_is_flip_pending = sym.Resolve<IsFlipPendingFn>("libSceVideoOut", "zgXifHT9ErY");
        vo_get_flip_status = sym.Resolve<GetFlipStatusFn>("libSceVideoOut", "SbU3dwp80lQ");
        vo_get_vblank_status = sym.Resolve<GetVblankStatusFn>("libSceVideoOut", "1FZBKy8HeNU");
        vo_wait_vblank = sym.Resolve<WaitVblankFn>("libSceVideoOut", "j6RaAUlaLv0");
        vo_add_vblank_ev = sym.Resolve<AddVblankEventFn>("libSceVideoOut", "Xru92wHJRmg");
        vo_del_vblank_ev = sym.Resolve<DelVblankEventFn>("libSceVideoOut", "oNOQn3knW6s");
        vo_add_flip_ev = sym.Resolve<AddFlipEventFn>("libSceVideoOut", "HXzjK9yI30k");
        vo_del_flip_ev = sym.Resolve<DelFlipEventFn>("libSceVideoOut", "-Ozn0F1AFRg");
        vo_set_flip_rate = sym.Resolve<SetFlipRateFn>("libSceVideoOut", "CBiu4mCE1DA");
        vo_get_ev_id = sym.Resolve<GetEventIdFn>("libSceVideoOut", "U2JJtSqNKZI");
        vo_get_ev_data = sym.Resolve<GetEventDataFn>("libSceVideoOut", "rWUTcKdkUzQ");
        vo_get_ev_count = sym.Resolve<GetEventCountFn>("libSceVideoOut", "Mt4QHHkxkOc");

        eq_create = sym.Resolve<CreateEqFn>("libkernel", "D0OdFMjp46I");
        eq_delete = sym.Resolve<DeleteEqFn>("libkernel", "jpFjmgAC5AE");
        eq_wait = sym.Resolve<WaitEqFn>("libkernel", "fzyMKs9kim0");
    }

    s32 OpenAndRegisterTwoBuffers() const {
        const s32 handle = vo_open(0, 0, 0, nullptr);
        assert(handle == 1);
        BbVideoOut::BufferAttribute attr{};
        vo_set_attr(&attr, BbVideoOut::PixelFormat::A8B8G8R8Srgb,
                    static_cast<u32>(BbVideoOut::TilingMode::Tile), 0, 1920, 1080, 1920);
        void* addrs[2] = {reinterpret_cast<void*>(0x1000'0000ull),
                          reinterpret_cast<void*>(0x1080'0000ull)};
        const s32 group = vo_reg_bufs(handle, 0, addrs, 2, &attr);
        assert(group == 0);
        return handle;
    }
};

void WaitUntilFlipCount(const GuestApi& api, s32 handle, u64 expected,
                        std::chrono::milliseconds timeout = std::chrono::milliseconds(500)) {
    const auto deadline = SteadyClock::now() + timeout;
    while (SteadyClock::now() < deadline) {
        BbVideoOut::FlipStatus fs{};
        assert(api.vo_get_flip_status(handle, &fs) == 0);
        if (fs.count >= expected) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
    assert(false && "Timed out waiting for FlipStatus::count");
}

// ---------------------------------------------------------------------------
// 1. Default =0 rollback and dynamic env toggling
// ---------------------------------------------------------------------------
void TestDefaultOptInAndEnvToggle() {
    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", nullptr);
    BbFrameRate::SetLimit(0);
    g_host.vblank_hz.store(60u, std::memory_order_release);
    g_host.frame_limit.store(0u, std::memory_order_release);

    {
        BbVideoOut::Display disp(1920, 1080);
        assert(!disp.IsDeadlineWaitEnabled());
        assert(bb_env_on("BB_VBLANK_DEADLINE_WAIT") == 0);
    }

    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", "1");
    {
        BbVideoOut::Display disp(1920, 1080);
        assert(disp.IsDeadlineWaitEnabled());
        assert(bb_env_on("BB_VBLANK_DEADLINE_WAIT") == 1);
    }

    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", "0");
    {
        BbVideoOut::Display disp(1920, 1080);
        assert(!disp.IsDeadlineWaitEnabled());
        assert(bb_env_on("BB_VBLANK_DEADLINE_WAIT") == 0);
    }
    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", nullptr);
}

// ---------------------------------------------------------------------------
// 2. 1000 Hz + immediate_flips + flip_rate=0 (~40 FPS: 8 flips in 200 ms)
//    Wakeup reduction, zero idle spin, and drift-free monotonic VblankStatus
// ---------------------------------------------------------------------------
struct RunMetrics {
    u64 wakeups = 0;
    u64 thread_cpu_ns = 0;
    u64 count_delta = 0;
    u64 pt_delta_us = 0;
    u64 tsc_delta = 0;
};

RunMetrics RunUncapped1000Hz8Flips200Ms(bool deadline_wait) {
    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", deadline_wait ? "1" : "0");
    SetEnvVar("BB_PRESENT_THREAD", "1");
    SetEnvVar("BB_HONEST_FLIPS", "0");
    BbFrameRate::SetLimit(0);

    // Match the Steam Deck uncap configuration: 1000 Hz vblank, 480 FPS cap, uncapped flag.
    g_host.ResetCounters();
    g_host.vblank_hz.store(1000u, std::memory_order_release);
    g_host.frame_limit.store(480u, std::memory_order_release);
    g_host.emu_flags.store(BINE_EMU_FLAG_UNCAPPED_VBLANK, std::memory_order_release);

    GuestApi api;
    api.Init();
    const s32 handle = api.OpenAndRegisterTwoBuffers();
    BbVideoOut::Display* disp = BbVideoOut::ActiveDisplay();
    assert(disp != nullptr);
    assert(disp->IsDeadlineWaitEnabled() == deadline_wait);

    // Let VblankThread settle after Open().
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    BbVideoOut::VblankStatus vb_prev{};
    assert(api.vo_get_vblank_status(handle, &vb_prev) == 0);
    const BbVideoOut::VblankStatus vb_start = vb_prev;

    const u64 wake_start = disp->VblankWakeupCount();
#ifndef _WIN32
    const u64 cpu_start = ReadThreadCpuNs(disp->VblankThreadNativeHandle());
#else
    const u64 cpu_start = 0;
#endif
    const auto wall_start = SteadyClock::now();

    // 8 flips spaced by 25 ms (~200 ms total, ~40 FPS equivalent).
    for (int i = 0; i < 8; ++i) {
        assert(api.vo_submit_flip(handle, i & 1, 1, 100 + i) == 0);
        WaitUntilFlipCount(api, handle, static_cast<u64>(i + 1));

        BbVideoOut::VblankStatus vb_cur{};
        assert(api.vo_get_vblank_status(handle, &vb_cur) == 0);
        assert(vb_cur.count >= vb_prev.count);
        assert(vb_cur.process_time >= vb_prev.process_time);
        assert(vb_cur.tsc >= vb_prev.tsc);
        vb_prev = vb_cur;

        std::this_thread::sleep_until(wall_start + std::chrono::milliseconds((i + 1) * 25));
    }

    BbVideoOut::VblankStatus vb_end{};
    assert(api.vo_get_vblank_status(handle, &vb_end) == 0);
    assert(vb_end.count > vb_start.count);
    assert(vb_end.process_time > vb_start.process_time);
    assert(vb_end.tsc > vb_start.tsc);

    const u64 wake_end = disp->VblankWakeupCount();
#ifndef _WIN32
    const u64 cpu_end = ReadThreadCpuNs(disp->VblankThreadNativeHandle());
#else
    const u64 cpu_end = 0;
#endif

    // If deadline_wait is enabled, also verify pure idle (50 ms with 0 flips -> 0 wakeups, ~0 CPU)
    // and sub-millisecond polling phase stability (40 polls x 250 us = ~10 ms -> ~10 ticks, no drift).
    if (deadline_wait) {
        const u64 idle_w0 = disp->VblankWakeupCount();
#ifndef _WIN32
        const u64 idle_cpu0 = ReadThreadCpuNs(disp->VblankThreadNativeHandle());
#endif
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const u64 idle_w1 = disp->VblankWakeupCount();
        assert(idle_w1 == idle_w0);
#ifndef _WIN32
        const u64 idle_cpu1 = ReadThreadCpuNs(disp->VblankThreadNativeHandle());
        // Idle queue must block purely in futex wait: < 250 us CPU across 50 ms (< 0.5%).
        assert(idle_cpu1 - idle_cpu0 < 250'000ull);
#endif

        BbVideoOut::VblankStatus sub_start{};
        assert(api.vo_get_vblank_status(handle, &sub_start) == 0);
        BbVideoOut::VblankStatus sub_last = sub_start;
        const auto poll_t0 = SteadyClock::now();
        for (int p = 1; p <= 48; ++p) {
            std::this_thread::sleep_until(poll_t0 + std::chrono::microseconds(p * 250));
            BbVideoOut::VblankStatus sub_cur{};
            assert(api.vo_get_vblank_status(handle, &sub_cur) == 0);
            assert(sub_cur.count >= sub_last.count);
            assert(sub_cur.process_time >= sub_last.process_time);
            assert(sub_cur.tsc >= sub_last.tsc);
            if (sub_cur.count > sub_last.count) {
                assert(sub_cur.process_time > sub_last.process_time);
                assert(sub_cur.tsc > sub_last.tsc);
            }
            sub_last = sub_cur;
        }
        const auto poll_elapsed_us = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - poll_t0)
                .count());
        const u64 expected_sub_ticks = poll_elapsed_us / 1000ull;
        const u64 actual_sub_ticks = sub_last.count - sub_start.count;
        // Must stay within +-2 ticks of exact elapsed wall time (zero cumulative remainder loss).
        assert(actual_sub_ticks + 2 >= expected_sub_ticks);
        assert(actual_sub_ticks <= expected_sub_ticks + 2);
    }

    BbVideoOut::ShutdownVideoOut();
    return RunMetrics{
        .wakeups = wake_end - wake_start,
        .thread_cpu_ns = cpu_end - cpu_start,
        .count_delta = vb_end.count - vb_start.count,
        .pt_delta_us = vb_end.process_time - vb_start.process_time,
        .tsc_delta = vb_end.tsc - vb_start.tsc,
    };
}

void Test1000HzDeadlineWaitVsLegacy() {
    const RunMetrics legacy = RunUncapped1000Hz8Flips200Ms(false);
    const RunMetrics opt = RunUncapped1000Hz8Flips200Ms(true);

    std::printf("[Wave9B] 1000 Hz / 200 ms / 8 flips: legacy wakeups=%llu (cpu=%.3f ms), "
                "deadline_wait wakeups=%llu (cpu=%.3f ms), count_delta=%llu, pt_delta=%llu us\n",
                static_cast<unsigned long long>(legacy.wakeups),
                double(legacy.thread_cpu_ns) / 1e6,
                static_cast<unsigned long long>(opt.wakeups),
                double(opt.thread_cpu_ns) / 1e6,
                static_cast<unsigned long long>(opt.count_delta),
                static_cast<unsigned long long>(opt.pt_delta_us));

    // Legacy 1000 Hz wakes ~200+ times over 200 ms; BB_VBLANK_DEADLINE_WAIT=1 wakes ~8 times!
    assert(legacy.wakeups >= 140);
    assert(opt.wakeups >= 7 && opt.wakeups <= 16);
    assert(opt.wakeups * 8 <= legacy.wakeups);

    // Monotonic VblankStatus proportional to ~200 ms at 1000 Hz and 3.0 GHz TSC.
    assert(opt.count_delta >= 180 && opt.count_delta <= 260);
    assert(opt.pt_delta_us >= 180'000ull && opt.pt_delta_us <= 260'000ull);
    const u64 expected_tsc_min = 180'000'000ull * 3ull; // 180 ms * 3 GHz
    const u64 expected_tsc_max = 260'000'000ull * 3ull;
    assert(opt.tsc_delta >= expected_tsc_min && opt.tsc_delta <= expected_tsc_max);

#ifndef _WIN32
    // Under < 1% CPU target: 1% of 200 ms is 2.0 ms (in practice opt.thread_cpu_ns is ~0.05-0.3 ms).
    assert(opt.thread_cpu_ns < 2'000'000ull);
#endif
}

// ---------------------------------------------------------------------------
// 3. Active WaitVblank() & active vblank equeue + return to lazy sleep
// ---------------------------------------------------------------------------
void TestActiveVblankObserversAndLazyReturn() {
    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", "1");
    SetEnvVar("BB_PRESENT_THREAD", "1");
    SetEnvVar("BB_HONEST_FLIPS", "0");
    BbFrameRate::SetLimit(0);

    // 250 Hz -> 4.0 ms vblank period so phase and coalescing checks are crisp and fast.
    g_host.ResetCounters();
    g_host.vblank_hz.store(250u, std::memory_order_release);
    g_host.frame_limit.store(0u, std::memory_order_release);
    g_host.emu_flags.store(BINE_EMU_FLAG_UNCAPPED_VBLANK, std::memory_order_release);

    GuestApi api;
    api.Init();
    const s32 handle = api.OpenAndRegisterTwoBuffers();
    BbVideoOut::Display* disp = BbVideoOut::ActiveDisplay();
    assert(disp != nullptr);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    // A) WaitVblank() wakes in phase across 5 consecutive ticks and then returns to lazy mode.
    BbVideoOut::VblankStatus before_wait{};
    assert(api.vo_get_vblank_status(handle, &before_wait) == 0);
    const auto wait_t0 = SteadyClock::now();
    for (int i = 0; i < 5; ++i) {
        assert(api.vo_wait_vblank(handle) == 0);
        BbVideoOut::VblankStatus cur{};
        assert(api.vo_get_vblank_status(handle, &cur) == 0);
        assert(cur.count > before_wait.count);
        assert(cur.process_time > before_wait.process_time);
        assert(cur.tsc > before_wait.tsc);
        before_wait = cur;
    }
    const auto wait_elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - wait_t0).count();
    // 5 vblanks at 4 ms: first wait is 0..4 ms + four full 4 ms periods => ~16..45 ms.
    assert(wait_elapsed_ms >= 14 && wait_elapsed_ms <= 80);

    // Verify automatic return to lazy sleep once no WaitVblank callers remain.
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    const u64 w_idle0 = disp->VblankWakeupCount();
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const u64 w_idle1 = disp->VblankWakeupCount();
    assert(w_idle1 == w_idle0);

    // B) Active vblank equeue: subscribe after lazy idle -> past ticks must NOT spuriously fire;
    //    subsequent ticks must fire in phase with exact payload and coalesced count!
    BbKernel::EqueueHandle eq = 0;
    assert(api.eq_create(&eq, "vblank_eq") == 0);
    BbVideoOut::VblankStatus at_sub{};
    assert(api.vo_get_vblank_status(handle, &at_sub) == 0);
    assert(api.vo_add_vblank_ev(eq, handle, reinterpret_cast<void*>(0xCAFE)) == 0);

    s64 last_ev_vblank = -1;
    for (int i = 0; i < 4; ++i) {
        BbKernel::Event ev{};
        int out_n = 0;
        u32 timeout_us = 100'000;
        assert(api.eq_wait(eq, &ev, 1, &out_n, &timeout_us) == 0);
        assert(out_n == 1);
        assert(api.vo_get_ev_id(&ev) == 1); // EventId::Vblank
        assert(ev.udata == reinterpret_cast<void*>(0xCAFE));

        s64 ev_data = 0;
        assert(api.vo_get_ev_data(&ev, &ev_data) == 0);
        const s32 ev_count = api.vo_get_ev_count(&ev);
        assert(ev_count >= 1);
        assert(ev_data >= static_cast<s64>(at_sub.count));
        if (last_ev_vblank >= 0) {
            assert(ev_data == last_ev_vblank + ev_count);
        }
        last_ev_vblank = ev_data;
    }

    // Let ~4 ticks accumulate without reading the equeue -> verify coalesced count & payload delta.
    std::this_thread::sleep_for(std::chrono::milliseconds(17));
    {
        BbKernel::Event ev{};
        int out_n = 0;
        u32 timeout_us = 50'000;
        assert(api.eq_wait(eq, &ev, 1, &out_n, &timeout_us) == 0);
        assert(out_n == 1);
        s64 ev_data = 0;
        assert(api.vo_get_ev_data(&ev, &ev_data) == 0);
        const s32 ev_count = api.vo_get_ev_count(&ev);
        assert(ev_count >= 3);
        assert(ev_data == last_ev_vblank + ev_count);
    }

    // Unsubscribe and verify immediate return to lazy sleep (0 wakeups across 32 ms = 8 periods).
    assert(api.vo_del_vblank_ev(eq, handle) == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    const u64 w_after_del0 = disp->VblankWakeupCount();
    std::this_thread::sleep_for(std::chrono::milliseconds(32));
    const u64 w_after_del1 = disp->VblankWakeupCount();
    assert(w_after_del1 == w_after_del0);

    assert(api.eq_delete(eq) == 0);

    // C) Deleting an active vblank equeue via sceKernelDeleteEqueue WITHOUT calling
    //    sceVideoOutDeleteVblankEvent must automatically prune the dead handle and return to lazy mode.
    BbKernel::EqueueHandle orphan_eq = 0;
    assert(api.eq_create(&orphan_eq, "orphan_vb_eq") == 0);
    assert(api.vo_add_vblank_ev(orphan_eq, handle, nullptr) == 0);
    {
        BbKernel::Event ev{};
        int out_n = 0;
        u32 timeout_us = 50'000;
        assert(api.eq_wait(orphan_eq, &ev, 1, &out_n, &timeout_us) == 0);
        assert(out_n == 1);
    }
    assert(api.eq_delete(orphan_eq) == 0);
    // Allow one 4-ms tick to observe and prune the deleted equeue, then verify 0 wakeups over 32 ms.
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    const u64 w_orphan0 = disp->VblankWakeupCount();
    std::this_thread::sleep_for(std::chrono::milliseconds(32));
    const u64 w_orphan1 = disp->VblankWakeupCount();
    assert(w_orphan1 == w_orphan0);

    BbVideoOut::ShutdownVideoOut();
}

// ---------------------------------------------------------------------------
// 4. flip_rate (0 -> 1 -> 0), live BbFrameRate::SetLimit(), open/close/reopen,
//    BB_PRESENT_THREAD=0/1, BB_HONEST_FLIPS=0/1, and fast shutdown
// ---------------------------------------------------------------------------
void TestStateTransitionsAndShutdown() {
    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", "1");
    SetEnvVar("BB_PRESENT_THREAD", "1");
    SetEnvVar("BB_HONEST_FLIPS", "0");
    BbFrameRate::SetLimit(0);

    // 4A. Pre-open (!port.is_open) at 1000 Hz must cap blank-frame wakeups to ~60 Hz (~3-5 in 60 ms)
    //     and Open -> Close -> Reopen must preserve ABI and clean operation.
    {
        g_host.ResetCounters();
        g_host.vblank_hz.store(1000u, std::memory_order_release);
        g_host.frame_limit.store(0u, std::memory_order_release);
        g_host.emu_flags.store(BINE_EMU_FLAG_UNCAPPED_VBLANK, std::memory_order_release);

        GuestApi api;
        api.Init();
        BbVideoOut::Display* disp = BbVideoOut::ActiveDisplay();
        assert(disp != nullptr);

        const u64 w0 = disp->VblankWakeupCount();
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        const u64 w1 = disp->VblankWakeupCount();
        // ~16.67 ms blank cadence over 60 ms => ~3-4 wakeups, NOT ~60 wakeups!
        assert(w1 - w0 <= 8);
        assert(g_host.presented_blank_frames.load(std::memory_order_relaxed) >= 2);

        // Open -> Flip -> Close -> Reopen -> Flip.
        const s32 h1 = api.OpenAndRegisterTwoBuffers();
        assert(api.vo_submit_flip(h1, 0, 1, 11) == 0);
        WaitUntilFlipCount(api, h1, 1);

        assert(api.vo_close(h1) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        BbVideoOut::VblankStatus post_close_vb{};
        assert(api.vo_get_vblank_status(h1, &post_close_vb) == 0);
        assert(post_close_vb.count >= 3);

        const s32 h2 = api.OpenAndRegisterTwoBuffers();
        assert(h2 == 1);
        assert(api.vo_submit_flip(h2, 1, 1, 22) == 0);
        WaitUntilFlipCount(api, h2, 1);

        // Fast shutdown while !is_open (inside 16.67 ms blank wait): must finish in < 10 ms!
        assert(api.vo_close(h2) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const auto shut_t0 = SteadyClock::now();
        BbVideoOut::ShutdownVideoOut();
        const auto shut_us =
            std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - shut_t0)
                .count();
        assert(shut_us < 10'000);
    }

    // 4B. flip_rate switching: 0 -> 1 -> 0 at 100 Hz (10 ms vblank period).
    {
        g_host.ResetCounters();
        g_host.vblank_hz.store(100u, std::memory_order_release);
        g_host.frame_limit.store(0u, std::memory_order_release);
        g_host.emu_flags.store(BINE_EMU_FLAG_UNCAPPED_VBLANK, std::memory_order_release);

        GuestApi api;
        api.Init();
        const s32 handle = api.OpenAndRegisterTwoBuffers();

        // flip_rate = 0 with uncapped_vblank: immediate flips (< 5 ms for 2 flips).
        const auto t_fast0 = SteadyClock::now();
        assert(api.vo_submit_flip(handle, 0, 1, 1) == 0);
        WaitUntilFlipCount(api, handle, 1);
        assert(api.vo_submit_flip(handle, 1, 1, 2) == 0);
        WaitUntilFlipCount(api, handle, 2);
        const auto fast_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t_fast0)
                .count();
        assert(fast_ms < 10);

        // flip_rate = 1 (every 2 vblanks = 20 ms at 100 Hz): 2 intervals must take >= 35 ms.
        assert(api.vo_set_flip_rate(handle, 1) == 0);
        assert(api.vo_submit_flip(handle, 0, 1, 3) == 0);
        WaitUntilFlipCount(api, handle, 3);
        const auto t_div0 = SteadyClock::now();
        assert(api.vo_submit_flip(handle, 1, 1, 4) == 0);
        WaitUntilFlipCount(api, handle, 4);
        assert(api.vo_submit_flip(handle, 0, 1, 5) == 0);
        WaitUntilFlipCount(api, handle, 5);
        const auto div_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t_div0)
                .count();
        assert(div_ms >= 34 && div_ms <= 90);

        // Switch back flip_rate = 0 while a flip is queued: wakes immediately instead of waiting 20 ms!
        assert(api.vo_submit_flip(handle, 1, 1, 6) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const auto t_unlock0 = SteadyClock::now();
        assert(api.vo_set_flip_rate(handle, 0) == 0);
        WaitUntilFlipCount(api, handle, 6);
        const auto unlock_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t_unlock0)
                .count();
        assert(unlock_ms < 10);

        BbVideoOut::ShutdownVideoOut();
    }

    // 4C. Live BbFrameRate::SetLimit() pacing + immediate wakeup on SetLimit(0) + fast shutdown
    //     while blocked on a 30 FPS flip deadline.
    {
        g_host.ResetCounters();
        g_host.vblank_hz.store(1000u, std::memory_order_release);
        g_host.frame_limit.store(0u, std::memory_order_release);
        g_host.emu_flags.store(BINE_EMU_FLAG_UNCAPPED_VBLANK, std::memory_order_release);
        BbFrameRate::SetLimit(50); // 20 ms period

        GuestApi api;
        api.Init();
        const s32 handle = api.OpenAndRegisterTwoBuffers();

        assert(api.vo_submit_flip(handle, 0, 1, 10) == 0);
        WaitUntilFlipCount(api, handle, 1);
        const auto t_lim0 = SteadyClock::now();
        assert(api.vo_submit_flip(handle, 1, 1, 11) == 0);
        WaitUntilFlipCount(api, handle, 2);
        assert(api.vo_submit_flip(handle, 0, 1, 12) == 0);
        WaitUntilFlipCount(api, handle, 3);
        const auto lim_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t_lim0)
                .count();
        assert(lim_ms >= 35 && lim_ms <= 85);

        // Lower to 30 FPS (33.3 ms), queue a flip so VblankThread sleeps on next_flip, then after
        // 3 ms relax via BbFrameRate::SetLimit(0) -> flip must complete immediately (< 10 ms)!
        BbFrameRate::SetLimit(30);
        assert(api.vo_submit_flip(handle, 1, 1, 13) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        const auto t_rel0 = SteadyClock::now();
        BbFrameRate::SetLimit(0);
        WaitUntilFlipCount(api, handle, 4);
        const auto rel_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t_rel0)
                .count();
        assert(rel_ms < 10);

        // Re-arm 30 FPS limit, queue another flip so VblankThread enters a ~33 ms wait, and test
        // immediate shutdown (< 10 ms without waiting out the 33 ms deadline!).
        BbFrameRate::SetLimit(30);
        assert(api.vo_submit_flip(handle, 0, 1, 14) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const auto shut_t0 = SteadyClock::now();
        BbVideoOut::ShutdownVideoOut();
        const auto shut_us =
            std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - shut_t0)
                .count();
        assert(shut_us < 10'000);
        BbFrameRate::SetLimit(0);
    }

    // 4D. BB_PRESENT_THREAD=0 and BB_HONEST_FLIPS=1 combinations.
    for (int present_thread : {0, 1}) {
        for (int honest_flips : {0, 1}) {
            SetEnvVar("BB_PRESENT_THREAD", present_thread ? "1" : "0");
            SetEnvVar("BB_HONEST_FLIPS", honest_flips ? "1" : "0");
            g_host.ResetCounters();
            g_host.vblank_hz.store(1000u, std::memory_order_release);
            g_host.frame_limit.store(0u, std::memory_order_release);
            g_host.wait_rendered_sleep_us.store(honest_flips ? 1500u : 0u,
                                                std::memory_order_relaxed);

            GuestApi api;
            api.Init();
            const s32 handle = api.OpenAndRegisterTwoBuffers();

            BbVideoOut::VblankStatus vb0{};
            assert(api.vo_get_vblank_status(handle, &vb0) == 0);
            for (int f = 0; f < 4; ++f) {
                assert(api.vo_submit_flip(handle, f & 1, 1, 500 + f) == 0);
                WaitUntilFlipCount(api, handle, static_cast<u64>(f + 1));
            }
            BbVideoOut::VblankStatus vb1{};
            assert(api.vo_get_vblank_status(handle, &vb1) == 0);
            assert(vb1.count >= vb0.count);
            assert(vb1.process_time >= vb0.process_time);
            assert(vb1.tsc >= vb0.tsc);
            if (honest_flips) {
                assert(g_host.wait_rendered_calls.load(std::memory_order_relaxed) == 4);
                assert(vb1.count >= vb0.count + 5); // >= 4 * 1.5 ms
            } else {
                assert(g_host.wait_rendered_calls.load(std::memory_order_relaxed) == 0);
            }
            BbVideoOut::ShutdownVideoOut();
        }
    }
    SetEnvVar("BB_PRESENT_THREAD", "1");
    SetEnvVar("BB_HONEST_FLIPS", "0");
}

// ---------------------------------------------------------------------------
// 5. Multithreaded stress test: zero deadlocks / races / monotonicity inversions
// ---------------------------------------------------------------------------
void TestMultithreadedStressNoDeadlock() {
    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", "1");
    SetEnvVar("BB_PRESENT_THREAD", "1");
    SetEnvVar("BB_HONEST_FLIPS", "0");
    SetEnvVar("BB_FLIP_AHEAD", "1");
    BbFrameRate::SetLimit(0);

    g_host.ResetCounters();
    g_host.vblank_hz.store(1000u, std::memory_order_release);
    g_host.frame_limit.store(480u, std::memory_order_release);
    g_host.emu_flags.store(BINE_EMU_FLAG_UNCAPPED_VBLANK, std::memory_order_release);

    GuestApi api;
    api.Init();
    const s32 handle = api.OpenAndRegisterTwoBuffers();
    BbVideoOut::Display* disp = BbVideoOut::ActiveDisplay();
    assert(disp != nullptr);
    BbVideoOut::Port* port = disp->GetPort(handle);
    assert(port != nullptr);

    BbKernel::EqueueHandle vblank_eq = 0;
    BbKernel::EqueueHandle flip_eq = 0;
    assert(api.eq_create(&vblank_eq, "stress_vb_eq") == 0);
    assert(api.eq_create(&flip_eq, "stress_fl_eq") == 0);

    std::atomic<bool> stop{false};
    std::latch start_latch{6};

    // Thread 1: EOP flips exercising BB_FLIP_AHEAD buffer_labels handoff.
    std::thread flip_producer([&] {
        start_latch.arrive_and_wait();
        int idx = 0;
        s64 arg = 1;
        while (!stop.load(std::memory_order_relaxed)) {
            while (api.vo_is_flip_pending(handle) > 8 && !stop.load(std::memory_order_relaxed)) {
                std::this_thread::yield();
            }
            {
                std::scoped_lock lk{port->vblank_mutex};
                port->buffer_labels[idx] = 1;
            }
            (void)disp->SubmitFlip(port, idx, arg++, true);
            idx ^= 1;
            std::this_thread::sleep_for(std::chrono::microseconds(600));
        }
    });

    // Thread 2: Non-EOP flips + FlipEvent subscription toggling.
    std::thread flip_observer([&] {
        start_latch.arrive_and_wait();
        s64 arg = 10'000;
        while (!stop.load(std::memory_order_relaxed)) {
            assert(api.vo_add_flip_ev(flip_eq, handle, nullptr) == 0);
            (void)api.vo_submit_flip(handle, -1, 1, arg++);
            BbKernel::Event ev{};
            int out_n = 0;
            u32 timeout_us = 5'000;
            (void)api.eq_wait(flip_eq, &ev, 1, &out_n, &timeout_us);
            assert(api.vo_del_flip_ev(flip_eq, handle) == 0);
            std::this_thread::sleep_for(std::chrono::microseconds(900));
        }
    });

    // Thread 3: High-frequency GetVblankStatus reader checking strict monotonicity.
    std::thread status_reader([&] {
        start_latch.arrive_and_wait();
        BbVideoOut::VblankStatus last{};
        assert(api.vo_get_vblank_status(handle, &last) == 0);
        while (!stop.load(std::memory_order_relaxed)) {
            BbVideoOut::VblankStatus cur{};
            assert(api.vo_get_vblank_status(handle, &cur) == 0);
            assert(cur.count >= last.count);
            assert(cur.process_time >= last.process_time);
            assert(cur.tsc >= last.tsc);
            last = cur;
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });

    // Thread 4: Concurrent WaitVblank caller.
    std::thread vblank_waiter([&] {
        start_latch.arrive_and_wait();
        while (!stop.load(std::memory_order_relaxed)) {
            assert(api.vo_wait_vblank(handle) == 0);
            std::this_thread::sleep_for(std::chrono::microseconds(400));
        }
    });

    // Thread 5: AddVblankEvent / WaitEqueue / DeleteVblankEvent churn.
    std::thread equeue_churn([&] {
        start_latch.arrive_and_wait();
        while (!stop.load(std::memory_order_relaxed)) {
            assert(api.vo_add_vblank_ev(vblank_eq, handle, nullptr) == 0);
            BbKernel::Event ev{};
            int out_n = 0;
            u32 timeout_us = 10'000;
            assert(api.eq_wait(vblank_eq, &ev, 1, &out_n, &timeout_us) == 0);
            assert(out_n == 1);
            assert(api.vo_del_vblank_ev(vblank_eq, handle) == 0);
            std::this_thread::sleep_for(std::chrono::microseconds(700));
        }
    });

    // Thread 6: Live SetFlipRate & BbFrameRate::SetLimit churn.
    std::thread rate_churn([&] {
        start_latch.arrive_and_wait();
        int step = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            assert(api.vo_set_flip_rate(handle, (step & 1)) == 0);
            const int limits[3] = {0, 240, 480};
            BbFrameRate::SetLimit(limits[step % 3]);
            ++step;
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
        assert(api.vo_set_flip_rate(handle, 0) == 0);
        BbFrameRate::SetLimit(0);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(160));
    stop.store(true, std::memory_order_release);

    flip_producer.join();
    flip_observer.join();
    status_reader.join();
    vblank_waiter.join();
    equeue_churn.join();
    rate_churn.join();

    // Drain all pending flips and verify all buffer_labels return to 0 cleanly (no stuck ahead count).
    const auto drain_deadline = SteadyClock::now() + std::chrono::milliseconds(500);
    while (api.vo_is_flip_pending(handle) > 0 && SteadyClock::now() < drain_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    assert(api.vo_is_flip_pending(handle) == 0);

    // Submit one final blank flip so prev_index's buffer_label is released too.
    assert(api.vo_submit_flip(handle, -1, 1, 999'999) == 0);
    while (api.vo_is_flip_pending(handle) > 0 && SteadyClock::now() < drain_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    {
        std::scoped_lock lk{port->vblank_mutex};
        assert(port->buffer_labels[0] == 0);
        assert(port->buffer_labels[1] == 0);
    }

    assert(api.eq_delete(vblank_eq) == 0);
    assert(api.eq_delete(flip_eq) == 0);
    BbVideoOut::ShutdownVideoOut();
    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", nullptr);
}

// ---------------------------------------------------------------------------
// 6. 60 Hz & 120 Hz vblank-locked and fixed BB_FPS_LIMIT modes
// ---------------------------------------------------------------------------
void Test60Hz120HzAndFixedFpsLimit() {
    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", "1");
    SetEnvVar("BB_PRESENT_THREAD", "1");
    SetEnvVar("BB_HONEST_FLIPS", "0");
    BbFrameRate::SetLimit(0);

    // 6A. Pure 120 Hz vblank-locked mode (BB_VBLANK_DECOUPLE_FLIP=0, emu_flags=0, frame_limit=0, flip_rate=0):
    //     idle -> 0 wakeups; flips align to ~8.33 ms vblanks; VblankStatus grows at 120 Hz.
    {
        SetEnvVar("BB_VBLANK_DECOUPLE_FLIP", "0");
        g_host.ResetCounters();
        g_host.vblank_hz.store(120u, std::memory_order_release);
        g_host.frame_limit.store(0u, std::memory_order_release);
        g_host.emu_flags.store(0u, std::memory_order_release);

        GuestApi api;
        api.Init();
        const s32 handle = api.OpenAndRegisterTwoBuffers();
        BbVideoOut::Display* disp = BbVideoOut::ActiveDisplay();
        assert(disp != nullptr);

        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const u64 idle0 = disp->VblankWakeupCount();
        std::this_thread::sleep_for(std::chrono::milliseconds(35));
        const u64 idle1 = disp->VblankWakeupCount();
        assert(idle1 == idle0);

        BbVideoOut::VblankStatus vb0{};
        assert(api.vo_get_vblank_status(handle, &vb0) == 0);
        const auto t0 = SteadyClock::now();
        for (int i = 0; i < 4; ++i) {
            assert(api.vo_submit_flip(handle, i & 1, 1, 700 + i) == 0);
            WaitUntilFlipCount(api, handle, static_cast<u64>(i + 1));
        }
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t0).count();
        // 3 full 120 Hz intervals (~25 ms) + first partial vblank (0..8.33 ms) => >= 22 ms.
        assert(elapsed_ms >= 21 && elapsed_ms <= 80);

        BbVideoOut::VblankStatus vb1{};
        assert(api.vo_get_vblank_status(handle, &vb1) == 0);
        assert(vb1.count >= vb0.count + 3);
        assert(vb1.process_time > vb0.process_time);
        assert(vb1.tsc > vb0.tsc);
        BbVideoOut::ShutdownVideoOut();
        SetEnvVar("BB_VBLANK_DECOUPLE_FLIP", nullptr);
    }

    // 6B. 60 Hz vblank + fixed BB_FPS_LIMIT=60 (emu_flags = 0, frame_limit = 60).
    {
        g_host.ResetCounters();
        g_host.vblank_hz.store(60u, std::memory_order_release);
        g_host.frame_limit.store(60u, std::memory_order_release);
        g_host.emu_flags.store(0u, std::memory_order_release);

        GuestApi api;
        api.Init();
        const s32 handle = api.OpenAndRegisterTwoBuffers();
        BbVideoOut::Display* disp = BbVideoOut::ActiveDisplay();
        assert(disp != nullptr);

        BbVideoOut::VblankStatus vb0{};
        assert(api.vo_get_vblank_status(handle, &vb0) == 0);
        assert(api.vo_submit_flip(handle, 0, 1, 801) == 0);
        WaitUntilFlipCount(api, handle, 1);

        const auto t0 = SteadyClock::now();
        assert(api.vo_submit_flip(handle, 1, 1, 802) == 0);
        WaitUntilFlipCount(api, handle, 2);
        assert(api.vo_submit_flip(handle, 0, 1, 803) == 0);
        WaitUntilFlipCount(api, handle, 3);
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t0).count();
        // 2 intervals at 60 FPS (~33.3 ms).
        assert(elapsed_ms >= 28 && elapsed_ms <= 80);

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        BbVideoOut::VblankStatus vb1{};
        assert(api.vo_get_vblank_status(handle, &vb1) == 0);
        assert(vb1.count >= vb0.count + 2);
        assert(vb1.process_time >= vb0.process_time + 30'000ull);
        assert(vb1.tsc > vb0.tsc);

        BbVideoOut::ShutdownVideoOut();
    }

    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", nullptr);
}

void TestDecoupleFlipFromVblank() {
    SetEnvVar("BB_PRESENT_THREAD", "1");
    SetEnvVar("BB_HONEST_FLIPS", "0");
    BbFrameRate::SetLimit(0);

    for (const char* deadline_wait : {"0", "1"}) {
        SetEnvVar("BB_VBLANK_DEADLINE_WAIT", deadline_wait);

        // 7A. Default BB_VBLANK_DECOUPLE_FLIP=1 at 60 Hz, flip_rate=0, frame_limit=0, emu_flags=0:
        //     flips complete immediately (< 5 ms) without waiting for 16.67 ms vblank ticks,
        //     while vblank_status.count keeps ticking strictly at 60 Hz.
        {
            SetEnvVar("BB_VBLANK_DECOUPLE_FLIP", nullptr);
            g_host.ResetCounters();
            g_host.vblank_hz.store(60u, std::memory_order_release);
            g_host.frame_limit.store(0u, std::memory_order_release);
            g_host.emu_flags.store(0u, std::memory_order_release);

            GuestApi api;
            api.Init();
            const s32 handle = api.OpenAndRegisterTwoBuffers();

            // Wait for initial vblank tick to settle, then submit a flip mid-period.
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
            const auto t_single0 = SteadyClock::now();
            assert(api.vo_submit_flip(handle, 0, 1, 901) == 0);
            WaitUntilFlipCount(api, handle, 1);
            const auto single_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t_single0)
                    .count();
            assert(single_ms < 5);

            // Submit 3 more flips back-to-back: must all finish in < 10 ms (not >= 33 ms).
            const auto t_burst0 = SteadyClock::now();
            for (int i = 0; i < 3; ++i) {
                assert(api.vo_submit_flip(handle, (i + 1) & 1, 1, 902 + i) == 0);
                WaitUntilFlipCount(api, handle, static_cast<u64>(i + 2));
            }
            const auto burst_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t_burst0)
                    .count();
            assert(burst_ms < 10);

            // Verify guest vblank_status.count stays on the 60 Hz pace (~5 ticks in 85 ms).
            BbVideoOut::VblankStatus vb0{};
            assert(api.vo_get_vblank_status(handle, &vb0) == 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(85));
            BbVideoOut::VblankStatus vb1{};
            assert(api.vo_get_vblank_status(handle, &vb1) == 0);
            const u64 vb_delta = vb1.count - vb0.count;
            assert(vb_delta >= 3 && vb_delta <= 8);

            BbVideoOut::ShutdownVideoOut();
        }

        // 7B. BB_VBLANK_DECOUPLE_FLIP=0 at 60 Hz, flip_rate=0: legacy vblank-coupled timing.
        {
            SetEnvVar("BB_VBLANK_DECOUPLE_FLIP", "0");
            g_host.ResetCounters();
            g_host.vblank_hz.store(60u, std::memory_order_release);
            g_host.frame_limit.store(0u, std::memory_order_release);
            g_host.emu_flags.store(0u, std::memory_order_release);

            GuestApi api;
            api.Init();
            const s32 handle = api.OpenAndRegisterTwoBuffers();

            const auto t0 = SteadyClock::now();
            for (int i = 0; i < 4; ++i) {
                assert(api.vo_submit_flip(handle, i & 1, 1, 910 + i) == 0);
                WaitUntilFlipCount(api, handle, static_cast<u64>(i + 1));
            }
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t0)
                    .count();
            // 3 full 60 Hz vblank intervals (~50 ms) + first partial vblank => >= 35 ms.
            assert(elapsed_ms >= 35 && elapsed_ms <= 140);

            BbVideoOut::ShutdownVideoOut();
            SetEnvVar("BB_VBLANK_DECOUPLE_FLIP", nullptr);
        }

        // 7C. BB_VBLANK_DECOUPLE_FLIP=1 with flip_rate=1 at 60 Hz: still waits (flip_rate + 1) vblanks.
        {
            SetEnvVar("BB_VBLANK_DECOUPLE_FLIP", nullptr);
            g_host.ResetCounters();
            g_host.vblank_hz.store(60u, std::memory_order_release);
            g_host.frame_limit.store(0u, std::memory_order_release);
            g_host.emu_flags.store(0u, std::memory_order_release);

            GuestApi api;
            api.Init();
            const s32 handle = api.OpenAndRegisterTwoBuffers();
            assert(api.vo_set_flip_rate(handle, 1) == 0);

            assert(api.vo_submit_flip(handle, 0, 1, 920) == 0);
            WaitUntilFlipCount(api, handle, 1);

            const auto t0 = SteadyClock::now();
            assert(api.vo_submit_flip(handle, 1, 1, 921) == 0);
            WaitUntilFlipCount(api, handle, 2);
            assert(api.vo_submit_flip(handle, 0, 1, 922) == 0);
            WaitUntilFlipCount(api, handle, 3);
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t0)
                    .count();
            // 2 flip intervals * (flip_rate + 1 = 2 vblanks) at 60 Hz (~66.7 ms) => >= 50 ms.
            assert(elapsed_ms >= 50 && elapsed_ms <= 150);

            BbVideoOut::ShutdownVideoOut();
        }
    }

    SetEnvVar("BB_VBLANK_DEADLINE_WAIT", nullptr);
    SetEnvVar("BB_VBLANK_DECOUPLE_FLIP", nullptr);
}

} // namespace

namespace Libraries::Kernel {
u64 PS4_SYSV_ABI sceKernelGetTscFrequency() {
    return g_host.tsc_hz.load(std::memory_order_relaxed);
}
u64 PS4_SYSV_ABI sceKernelReadTsc() {
    return HostReadTsc();
}
u64 PS4_SYSV_ABI sceKernelGetProcessTime() {
    return HostProcessTimeUs();
}
int* PS4_SYSV_ABI __Error() {
    static int err = 0;
    return &err;
}
} // namespace Libraries::Kernel

int main() {
    InitTestHostBridge();

    TestDefaultOptInAndEnvToggle();
    std::printf("[PASS] 1. BB_VBLANK_DEADLINE_WAIT=0 default and dynamic toggle\n");

    Test1000HzDeadlineWaitVsLegacy();
    std::printf("[PASS] 2. 1000 Hz / 200 ms / 8 flips wakeup reduction, idle CPU, & drift-free phase\n");

    TestActiveVblankObserversAndLazyReturn();
    std::printf("[PASS] 3. Active WaitVblank & vblank equeue phase/coalescing + lazy return\n");

    TestStateTransitionsAndShutdown();
    std::printf("[PASS] 4. flip_rate, live SetLimit, pre-open/close/reopen, present/honest, fast shutdown\n");

    TestMultithreadedStressNoDeadlock();
    std::printf("[PASS] 5. 6-thread concurrent VideoOut stress test (0 deadlocks / 0 inversions)\n");

    Test60Hz120HzAndFixedFpsLimit();
    std::printf("[PASS] 6. 60 Hz & 120 Hz vblank-locked and fixed BB_FPS_LIMIT modes\n");

    TestDecoupleFlipFromVblank();
    std::printf("[PASS] 7. BB_VBLANK_DECOUPLE_FLIP=1 immediate flips at 60 Hz, =0 fallback, & flip_rate>=1\n");

    return 0;
}
