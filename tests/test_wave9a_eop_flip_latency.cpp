// SPDX-License-Identifier: MPL-2.0
// Integration & regression tests for Wave 9A:
//   Part 1: BB_EOP_LATENCY_FLUSH=0|1 (SubmitCoalescer FromEnv, idle/draining flush, 50-EOP batching)
//   Part 2: BB_VO_FLIP_DEFER_LABEL_WAIT=0|1 (VideoOut fast path, <100 us GfxFlip non-blocking
//           deferral, stream-order presenter snapshot before buffer overwrite, immediate producer
//           tick flush poke, exact-once FIFO flip ordering, and port/buffer generation guards).

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "shim/bb_env.h"
#include "render/submit_coalescer.h"
#include "platform/ps4_common.h"
#include "platform/ps4_host_bridge.h"
#include "platform/interrupts.h"
#include "platform/videoout/display.h"
#include "platform/videoout/videoout.h"
#include "cp/command_processor.h"
#include "platform/kernel.h"
#include "platform/kernel/event_queue.h"
#include "platform/videoout/frame_stats.h"
#include "bbport_frame_rate.h"

// ---- Standalone host/platform stubs for linking real VideoOut + Display + BbIrq TUs ----

namespace BbCp::ZeroCp {
struct AssembledSubmissionPlan {};
struct ZeroCpCeState {};
class ZeroCpInFlightTracker {};
} // namespace BbCp::ZeroCp

std::unique_ptr<BbCp::CommandProcessor> liverpool{};

namespace {

struct MockGpuSignalEntry {
    std::uint64_t tick = 0;
    BineRastSignalCallbackFn fn = nullptr;
    void* ctx = nullptr;
    void (*destroy)(void*) = nullptr;
};

struct MockRenderState {
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<void*> active_rasterizer{nullptr};
    std::atomic<std::uint64_t> current_tick{1};
    std::atomic<int> has_unsubmitted{0};
    std::atomic<std::uint64_t> flush_calls{0};
    std::atomic<std::uint64_t> span_flush_calls{0};
    std::atomic<std::uint64_t> prepare_calls{0};
    std::atomic<std::uint64_t> present_calls{0};
    std::atomic<std::uint64_t> dropped_recycle_calls{0};
    std::vector<std::uint32_t> prepared_snapshots;
    std::vector<std::uint32_t> presented_snapshots;
    std::deque<MockGpuSignalEntry> pending_signals;

    void Reset() {
        std::scoped_lock lk{mutex};
        current_tick.store(1, std::memory_order_release);
        has_unsubmitted.store(0, std::memory_order_release);
        flush_calls.store(0, std::memory_order_release);
        span_flush_calls.store(0, std::memory_order_release);
        prepare_calls.store(0, std::memory_order_release);
        present_calls.store(0, std::memory_order_release);
        dropped_recycle_calls.store(0, std::memory_order_release);
        prepared_snapshots.clear();
        presented_snapshots.clear();
        while (!pending_signals.empty()) {
            auto e = pending_signals.front();
            pending_signals.pop_front();
            if (e.destroy && e.ctx) {
                e.destroy(e.ctx);
            }
        }
    }

    void CompleteUpToTick(std::uint64_t completed_tick) {
        std::vector<MockGpuSignalEntry> ready;
        {
            std::scoped_lock lk{mutex};
            while (!pending_signals.empty() && pending_signals.front().tick <= completed_tick) {
                ready.push_back(pending_signals.front());
                pending_signals.pop_front();
            }
        }
        for (const auto& sig : ready) {
            if (sig.fn) {
                sig.fn(sig.ctx);
            }
            if (sig.destroy && sig.ctx) {
                sig.destroy(sig.ctx);
            }
        }
    }
};

MockRenderState g_mock;
int g_dummy_rasterizer_token = 0x9A;

struct MockPreparedFrame {
    std::uint32_t snapshot_pixel = 0;
};

void* MockPrepFrame(const BineVoBufferGroup*, std::uint64_t cpu_addr) {
    const std::uint32_t pixel =
        cpu_addr != 0 ? __atomic_load_n(reinterpret_cast<const std::uint32_t*>(cpu_addr),
                                        __ATOMIC_ACQUIRE)
                      : 0u;
    auto* frame = new MockPreparedFrame{pixel};
    {
        std::scoped_lock lk{g_mock.mutex};
        g_mock.prepared_snapshots.push_back(pixel);
    }
    g_mock.prepare_calls.fetch_add(1, std::memory_order_acq_rel);
    return frame;
}

void* MockPrepBlank(std::int32_t) {
    return nullptr;
}

void MockPresent(void* raw_frame, std::int32_t, std::int32_t record_frame) {
    auto* frame = static_cast<MockPreparedFrame*>(raw_frame);
    if (record_frame != 0) {
        std::scoped_lock lk{g_mock.mutex};
        g_mock.presented_snapshots.push_back(frame ? frame->snapshot_pixel : 0u);
        g_mock.present_calls.fetch_add(1, std::memory_order_acq_rel);
        g_mock.cv.notify_all();
    } else if (frame != nullptr) {
        g_mock.dropped_recycle_calls.fetch_add(1, std::memory_order_acq_rel);
        g_mock.cv.notify_all();
    }
    delete frame;
}

void MockSetHdr(std::int32_t) {}
void MockRegVo(const BineVoBufferGroup*, std::uint64_t) {}
void MockLowLatencyEnd() {}
void MockFrameCapAdd(void*, std::uint64_t) {}
void MockFrameCapFlip(void*, std::uint64_t) {}

std::uint64_t MockCurrentTick(void*) {
    return g_mock.current_tick.load(std::memory_order_acquire);
}

std::int32_t MockHasUnsubmitted(void*) {
    return g_mock.has_unsubmitted.load(std::memory_order_acquire);
}

std::int32_t MockPipeSignals(void*) {
    return 0;
}

void MockFlushSpans(void*, std::uint32_t) {
    g_mock.span_flush_calls.fetch_add(1, std::memory_order_acq_rel);
}

void MockFlush(void*) {
    g_mock.flush_calls.fetch_add(1, std::memory_order_acq_rel);
    g_mock.has_unsubmitted.store(0, std::memory_order_release);
    g_mock.current_tick.fetch_add(1, std::memory_order_acq_rel);
}

void MockSignalAfterGpu(void*, BineRastSignalCallbackFn fn, void* ctx, void (*destroy)(void*),
                        std::uint64_t, std::uint64_t, std::uint32_t) {
    const std::uint64_t tick = g_mock.current_tick.load(std::memory_order_acquire);
    std::scoped_lock lk{g_mock.mutex};
    g_mock.pending_signals.push_back(MockGpuSignalEntry{
        .tick = tick,
        .fn = fn,
        .ctx = ctx,
        .destroy = destroy,
    });
}

BineRenderHostOps g_test_render_ops{};

void InstallMockRenderOps() {
    bine_render_host_ops_init(&g_test_render_ops);
    g_test_render_ops.presenter_prepare_frame = &MockPrepFrame;
    g_test_render_ops.presenter_prepare_blank_frame = &MockPrepBlank;
    g_test_render_ops.presenter_present = &MockPresent;
    g_test_render_ops.presenter_set_hdr = &MockSetHdr;
    g_test_render_ops.presenter_register_vo_surface = &MockRegVo;
    g_test_render_ops.low_latency_game_frame_end = &MockLowLatencyEnd;
    g_test_render_ops.frame_capture_add_display_buffer = &MockFrameCapAdd;
    g_test_render_ops.frame_capture_on_flip = &MockFrameCapFlip;
    g_test_render_ops.rasterizer_current_tick = &MockCurrentTick;
    g_test_render_ops.rasterizer_has_unsubmitted_signals = &MockHasUnsubmitted;
    g_test_render_ops.rasterizer_pipe_signals = &MockPipeSignals;
    g_test_render_ops.rasterizer_flush_pending_game_vk_spans = &MockFlushSpans;
    g_test_render_ops.rasterizer_flush = &MockFlush;
    g_test_render_ops.rasterizer_signal_after_gpu = &MockSignalAfterGpu;
    BinePs4::g_render_ops.store(&g_test_render_ops, std::memory_order_release);
}

void SetEnvSwitch(const char* name, const char* value) {
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
    bb_env_invalidate_cache();
}

void WaitFlipCount(BbVideoOut::Port* port, std::uint64_t expected) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (std::chrono::steady_clock::now() < deadline) {
        {
            std::scoped_lock lk{port->status_mutex};
            if (port->flip_status.count >= expected && port->flip_status.flip_pending_num == 0) {
                return;
            }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

BbVideoOut::BufferAttribute MakeValidAttribute() {
    BbVideoOut::BufferAttribute attr{};
    attr.pixel_format = BbVideoOut::PixelFormat::A8B8G8R8Srgb;
    attr.tiling_mode = BbVideoOut::TilingMode::Tile;
    attr.aspect_ratio = 0;
    attr.width = 1920;
    attr.height = 1080;
    attr.pitch_in_pixel = 1920;
    attr.option = 0;
    return attr;
}

} // namespace

namespace BinePs4 {
void SetCurrentThreadName(const char*) noexcept {}
void SleepUntil(std::chrono::steady_clock::time_point tp) noexcept {
    std::this_thread::sleep_until(tp);
}
void AccurateSleep(std::chrono::nanoseconds dur, std::chrono::steady_clock::time_point*,
                   bool) noexcept {
    std::this_thread::sleep_for(dur);
}
} // namespace BinePs4

namespace BbCp {
CommandProcessor::Work::~Work() = default;
CommandProcessor::~CommandProcessor() = default;
void* ActiveRasterizer() noexcept {
    return g_mock.active_rasterizer.load(std::memory_order_acquire);
}
} // namespace BbCp

namespace BbFrameRate {
bool Unlocked() {
    return true;
}
int Limit() {
    return 480;
}
} // namespace BbFrameRate

namespace BbVideoOut {
bool FrameStatsEnabled() {
    return false;
}
void OnFlipStats() {}
} // namespace BbVideoOut

namespace BbKernel {
EventQueue* FindQueue(EqueueHandle) {
    return nullptr;
}
void EventQueue::Add(const Event&, std::chrono::nanoseconds) {}
bool EventQueue::Remove(u64, s16) {
    return false;
}
bool EventQueue::Trigger(u64, s16, void*) {
    return false;
}
} // namespace BbKernel

namespace Libraries::Kernel {
u64 PS4_SYSV_ABI sceKernelReadTsc() {
    return static_cast<u64>(
        std::chrono::steady_clock::now().time_since_epoch().count());
}
u64 PS4_SYSV_ABI sceKernelGetTscFrequency() {
    return 1'000'000'000ull;
}
u64 PS4_SYSV_ABI sceKernelGetProcessTime() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}
} // namespace Libraries::Kernel

namespace {

// ---- Part 1: BB_EOP_LATENCY_FLUSH=0|1 via env + SubmitCoalescer ----
void TestPart1EnvAndBatching() {
    SetEnvSwitch("BB_EOP_LATENCY_FLUSH", nullptr);
    assert(!Vulkan::SubmitCoalescerConfig::FromEnv().eop_latency_flush);

    SetEnvSwitch("BB_EOP_LATENCY_FLUSH", "0");
    assert(!Vulkan::SubmitCoalescerConfig::FromEnv().eop_latency_flush);

    SetEnvSwitch("BB_EOP_LATENCY_FLUSH", "1");
    const auto cfg_on = Vulkan::SubmitCoalescerConfig::FromEnv();
    assert(cfg_on.eop_latency_flush);

    Vulkan::SubmitCoalescerConfig cfg = cfg_on;
    cfg.enabled = true;
    cfg.max_units = 768u;
    cfg.idle_min_units = 192u;
    cfg.max_coalesce_us = 6000ull;
    Vulkan::SubmitCoalescer coalescer{cfg};

    // 1a. GPU idle + unsubmitted EOP -> immediate FlushNow without 2 ms delay.
    coalescer.RecordGpuLabel(0x1000'0000ull, 1u, 10u, 1'000'000ull);
    Vulkan::BoundaryInputs idle_in{};
    idle_in.current_tick = 10u;
    idle_in.now_ns = 1'005'000ull; // 5 us
    idle_in.recorded_units = 4u;
    idle_in.unsubmitted_gpu_labels = coalescer.UnsubmittedGpuLabelCount(10u);
    idle_in.more_queued_submits = 0u;
    idle_in.is_gpu_idle_fn = [] { return true; };
    const auto d_idle = coalescer.DecideBoundary(idle_in);
    assert(d_idle.action == Vulkan::FlushAction::FlushNow);
    assert(d_idle.reason == Vulkan::FlushReason::GpuIdle);
    coalescer.OnFlushed(11u, idle_in.now_ns);

    // 1b. 50 intra-frame EOPs in a row with active GPU -> batching preserved (not 50 submits!).
    std::uint64_t tick = 11u;
    std::uint64_t now_ns = 2'000'000ull;
    std::uint32_t units = 0u;
    std::uint32_t submits = 0u;
    for (std::uint32_t i = 0; i < 50u; ++i) {
        units += 12u; // 600 total < 768 max_units
        now_ns += 10'000ull;
        coalescer.RecordGpuLabel(0x1000'1000ull + i * 8ull, i + 1u, tick, now_ns);
        const bool last = (i == 49u);
        Vulkan::BoundaryInputs in{};
        in.current_tick = tick;
        in.now_ns = now_ns;
        in.recorded_units = units;
        in.unsubmitted_gpu_labels = coalescer.UnsubmittedGpuLabelCount(tick);
        in.more_queued_submits = last ? 0u : (49u - i);
        in.is_gpu_idle_fn = [last] { return last; };
        in.is_gpu_draining_fn = [last] { return last; };
        const auto dec = coalescer.DecideBoundary(in);
        if (dec.action == Vulkan::FlushAction::FlushNow) {
            ++submits;
            ++tick;
            units = 0u;
            coalescer.OnFlushed(tick, now_ns);
        }
    }
    assert(submits == 1u);

    SetEnvSwitch("BB_EOP_LATENCY_FLUSH", nullptr);
}

// ---- Part 2a: BB_VO_FLIP_DEFER_LABEL_WAIT=1 fast path (`buffer_labels[buf_id] == 1`) ----
void TestPart2FastPathSynchronous() {
    SetEnvSwitch("BB_VO_FLIP_DEFER_LABEL_WAIT", "1");
    InstallMockRenderOps();
    g_mock.Reset();
    g_mock.active_rasterizer.store(&g_dummy_rasterizer_token, std::memory_order_release);

    BbVideoOut::RegisterLib(nullptr);
    BbVideoOut::Display* disp = BbVideoOut::GetDisplay();
    assert(disp != nullptr);

    const s32 handle = disp->Open();
    assert(handle == 1);
    BbVideoOut::Port* port = disp->GetPort(handle);
    assert(port != nullptr);

    alignas(64) std::array<std::uint32_t, 64> buf0{};
    alignas(64) std::array<std::uint32_t, 64> buf1{};
    buf0[0] = 0xCAFE'0001u;
    buf1[0] = 0xCAFE'0002u;
    void* addrs[2] = {buf0.data(), buf1.data()};
    const auto attr = MakeValidAttribute();
    assert(disp->RegisterBuffers(port, 0, addrs, 2, &attr) == 0);

    // Label already 1 before GfxFlip -> synchronous SubmitFlip on fast path.
    __atomic_store_n(&port->buffer_labels[0], 1ull, __ATOMIC_RELEASE);
    assert(BbVideoOut::sceVideoOutSubmitEopFlip(handle, 0, 0, 1001, nullptr) == 0);
    BbIrq::Raise(BbIrq::Line::GfxFlip);

    // Synchronous path already incremented submit_tsc and prepared frame inside Raise().
    assert(g_mock.prepare_calls.load(std::memory_order_acquire) == 1u);
    {
        std::scoped_lock lk{port->status_mutex};
        assert(port->flip_status.submit_tsc != 0u);
    }

    // Wait for VblankThread to present it once.
    {
        std::unique_lock lk{g_mock.mutex};
        const bool ok = g_mock.cv.wait_for(lk, std::chrono::milliseconds(500),
                                           [] { return g_mock.presented_snapshots.size() == 1u; });
        assert(ok);
        assert(g_mock.presented_snapshots[0] == 0xCAFE'0001u);
    }
    WaitFlipCount(port, 1u);
    {
        std::scoped_lock lk{port->status_mutex};
        assert(port->flip_status.count == 1u);
        assert(port->flip_status.flip_arg == 1001);
    }

    BbVideoOut::ShutdownLib();
    SetEnvSwitch("BB_VO_FLIP_DEFER_LABEL_WAIT", nullptr);
}

// ---- Part 2b: Deferred path (`buffer_labels[buf_id] == 0`):
//      Raise(GfxFlip) returns in < 100 us without holding IRQ mutex, snapshots frame in stream
//      order BEFORE buffer overwrite, pokes unsubmitted producer tick flush, and executes
//      SubmitFlip exactly once when producer_tick signals and writes buffer_labels[buf_id] = 1.
void TestPart2DeferredNonBlockingAndSnapshotOrder() {
    SetEnvSwitch("BB_VO_FLIP_DEFER_LABEL_WAIT", "1");
    InstallMockRenderOps();
    g_mock.Reset();
    g_mock.active_rasterizer.store(&g_dummy_rasterizer_token, std::memory_order_release);
    g_mock.current_tick.store(77u, std::memory_order_release);
    g_mock.has_unsubmitted.store(1, std::memory_order_release);

    BbVideoOut::RegisterLib(nullptr);
    BbVideoOut::Display* disp = BbVideoOut::GetDisplay();
    const s32 handle = disp->Open();
    assert(handle == 1);
    BbVideoOut::Port* port = disp->GetPort(handle);

    alignas(64) std::array<std::uint32_t, 64> buf0{};
    alignas(64) std::array<std::uint32_t, 64> buf1{};
    buf0[0] = 0x1111'AAAAu;
    buf1[0] = 0x2222'BBBBu;
    void* addrs[2] = {buf0.data(), buf1.data()};
    const auto attr = MakeValidAttribute();
    assert(disp->RegisterBuffers(port, 0, addrs, 2, &attr) == 0);

    // Warm up one fast flip so code pages/icache are hot before measuring < 100 us Raise latency.
    __atomic_store_n(&port->buffer_labels[0], 1ull, __ATOMIC_RELEASE);
    assert(BbVideoOut::sceVideoOutSubmitEopFlip(handle, 0, 0, 1, nullptr) == 0);
    BbIrq::Raise(BbIrq::Line::GfxFlip);
    {
        std::unique_lock lk{g_mock.mutex};
        assert(g_mock.cv.wait_for(lk, std::chrono::milliseconds(500),
                                  [] { return g_mock.presented_snapshots.size() == 1u; }));
    }

    WaitFlipCount(port, 1u);
    // Now test buffer 1 with buffer_labels[1] == 0 and unsubmitted producer_tick == 77!
    g_mock.current_tick.store(77u, std::memory_order_release);
    g_mock.has_unsubmitted.store(1, std::memory_order_release);
    const std::uint64_t flushes_before = g_mock.flush_calls.load(std::memory_order_acquire);
    __atomic_store_n(&port->buffer_labels[1], 0ull, __ATOMIC_RELEASE);

    assert(BbVideoOut::sceVideoOutSubmitEopFlip(handle, 1, 0, 2002, nullptr) == 0);

    // Measure BbIrq::Raise(GfxFlip) latency (take best of up to 2 attempts only if preempted,
    // first check directly that it never blocks on the 50 ms label wait!).
    const auto t0 = std::chrono::steady_clock::now();
    BbIrq::Raise(BbIrq::Line::GfxFlip);
    const auto t1 = std::chrono::steady_clock::now();
    const auto raise_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    std::printf("  BbIrq::Raise(GfxFlip) with label=0 took %lld us\n",
                static_cast<long long>(raise_us));
    assert(raise_us < 100);

    // 1. Frame image MUST already be snapshotted in stream order (`0x2222BBBB`) BEFORE next frame
    //    overwrites `buf1[0]`!
    assert(g_mock.prepare_calls.load(std::memory_order_acquire) == 2u);
    __atomic_store_n(&buf1[0], 0xDEAD'BEEFu, __ATOMIC_RELEASE);

    // 2. Unsubmitted `producer_tick == 77` MUST have triggered an immediate flush poke!
    assert(g_mock.flush_calls.load(std::memory_order_acquire) > flushes_before);

    // 3. While `buffer_labels[1] == 0`, `SubmitFlip` has NOT completed yet AND `BbIrq::Once` on
    //    `GfxFlip` is NOT blocked under the IRQ mutex!
    {
        const auto irq_t0 = std::chrono::steady_clock::now();
        bool probe_queued = false;
        BbIrq::Once(BbIrq::Line::GfxFlip, [&probe_queued](BbIrq::Line) { probe_queued = true; });
        const auto irq_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - irq_t0)
                                .count();
        assert(irq_us < 100);
        // Drain that dummy probe handler cleanly:
        BbIrq::Raise(BbIrq::Line::GfxFlip);
        assert(probe_queued);
    }
    assert(disp->HasPendingDeferredFlips());
    {
        std::scoped_lock lk{port->status_mutex};
        assert(port->flip_status.count == 1u);
    }

    // 4. Now GPU finishes `producer_tick == 77` and writes `buffer_labels[1] = 1`!
    const auto sig_t0 = std::chrono::steady_clock::now();
    __atomic_store_n(&port->buffer_labels[1], 1ull, __ATOMIC_RELEASE);
    g_mock.CompleteUpToTick(77u);

    {
        std::unique_lock lk{g_mock.mutex};
        const bool ok = g_mock.cv.wait_for(lk, std::chrono::milliseconds(500),
                                           [] { return g_mock.presented_snapshots.size() == 2u; });
        assert(ok);
        const auto wake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - sig_t0)
                                 .count();
        assert(wake_ms < 25); // woke immediately on signal, did NOT wait 50 ms timeout!
        // Must show the pre-overwrite stream-order snapshot `0x2222BBBB`, NOT `0xDEADBEEF`!
        assert(g_mock.presented_snapshots[1] == 0x2222'BBBBu);
    }

    // Verify SubmitFlip ran AT MOST ONCE (`count == 2`, `flip_arg == 2002`).
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    {
        std::scoped_lock lk{port->status_mutex};
        assert(port->flip_status.count == 2u);
        assert(port->flip_status.flip_arg == 2002);
        assert(port->flip_status.flip_pending_num == 0);
        assert(port->flip_status.gc_queue_num == 0);
    }
    assert(!disp->HasPendingDeferredFlips());

    BbVideoOut::ShutdownLib();
    SetEnvSwitch("BB_VO_FLIP_DEFER_LABEL_WAIT", nullptr);
}

// ---- Part 2c: Strict FIFO ordering when Flip #1 is deferred (`label=0`) and Flip #2 arrives
//      with `label=1` already set ----
void TestPart2StrictFifoOrdering() {
    SetEnvSwitch("BB_VO_FLIP_DEFER_LABEL_WAIT", "1");
    InstallMockRenderOps();
    g_mock.Reset();
    g_mock.active_rasterizer.store(&g_dummy_rasterizer_token, std::memory_order_release);
    g_mock.current_tick.store(10u, std::memory_order_release);

    BbVideoOut::RegisterLib(nullptr);
    BbVideoOut::Display* disp = BbVideoOut::GetDisplay();
    const s32 handle = disp->Open();
    BbVideoOut::Port* port = disp->GetPort(handle);

    alignas(64) std::array<std::uint32_t, 64> buf0{};
    alignas(64) std::array<std::uint32_t, 64> buf1{};
    buf0[0] = 0x3001u;
    buf1[0] = 0x3002u;
    void* addrs[2] = {buf0.data(), buf1.data()};
    const auto attr = MakeValidAttribute();
    assert(disp->RegisterBuffers(port, 0, addrs, 2, &attr) == 0);

    __atomic_store_n(&port->buffer_labels[0], 0ull, __ATOMIC_RELEASE);
    __atomic_store_n(&port->buffer_labels[1], 1ull, __ATOMIC_RELEASE);

    // Flip #1 (buf 0, label=0 -> deferred)
    g_mock.current_tick.store(10u, std::memory_order_release);
    assert(BbVideoOut::sceVideoOutSubmitEopFlip(handle, 0, 0, 301, nullptr) == 0);
    BbIrq::Raise(BbIrq::Line::GfxFlip);

    // Flip #2 (buf 1, label=1 -> MUST queue behind Flip #1, never overtaking it!)
    g_mock.current_tick.store(11u, std::memory_order_release);
    assert(BbVideoOut::sceVideoOutSubmitEopFlip(handle, 1, 0, 302, nullptr) == 0);
    BbIrq::Raise(BbIrq::Line::GfxFlip);

    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    {
        std::scoped_lock lk{g_mock.mutex};
        assert(g_mock.presented_snapshots.empty());
    }

    // Release Flip #1! Both Flip #1 (`0x3001`) then Flip #2 (`0x3002`) must complete in order!
    __atomic_store_n(&port->buffer_labels[0], 1ull, __ATOMIC_RELEASE);
    g_mock.CompleteUpToTick(11u);

    {
        std::unique_lock lk{g_mock.mutex};
        const bool ok = g_mock.cv.wait_for(lk, std::chrono::milliseconds(500),
                                           [] { return g_mock.presented_snapshots.size() == 2u; });
        assert(ok);
        assert(g_mock.presented_snapshots[0] == 0x3001u);
        assert(g_mock.presented_snapshots[1] == 0x3002u);
    }
    WaitFlipCount(port, 2u);
    {
        std::scoped_lock lk{port->status_mutex};
        assert(port->flip_status.count == 2u);
        assert(port->flip_status.flip_arg == 302);
    }

    BbVideoOut::ShutdownLib();
    SetEnvSwitch("BB_VO_FLIP_DEFER_LABEL_WAIT", nullptr);
}

// ---- Part 2d: Port Close/Reopen (`open_generation`) and Unregister/RegisterBuffers
//      (`buffer_generations`) guards prevent UAF and stale flips ----
void TestPart2CloseReopenAndBufferGenerationGuards() {
    SetEnvSwitch("BB_VO_FLIP_DEFER_LABEL_WAIT", "1");
    InstallMockRenderOps();
    g_mock.Reset();
    g_mock.active_rasterizer.store(&g_dummy_rasterizer_token, std::memory_order_release);
    g_mock.current_tick.store(50u, std::memory_order_release);

    BbVideoOut::RegisterLib(nullptr);
    BbVideoOut::Display* disp = BbVideoOut::GetDisplay();
    s32 handle = disp->Open();
    assert(handle == 1);
    BbVideoOut::Port* port = disp->GetPort(handle);

    alignas(64) std::array<std::uint32_t, 64> buf0{};
    alignas(64) std::array<std::uint32_t, 64> buf1{};
    buf0[0] = 0x4004u;
    buf1[0] = 0x5005u;
    void* addrs[2] = {buf0.data(), buf1.data()};
    const auto attr = MakeValidAttribute();
    assert(disp->RegisterBuffers(port, 0, addrs, 2, &attr) == 0);

    // 1. Defer a flip on buf 0 (`label == 0`), then Close + Reopen the port!
    __atomic_store_n(&port->buffer_labels[0], 0ull, __ATOMIC_RELEASE);
    assert(BbVideoOut::sceVideoOutSubmitEopFlip(handle, 0, 0, 404, nullptr) == 0);
    BbIrq::Raise(BbIrq::Line::GfxFlip);
    assert(disp->HasPendingDeferredFlips());

    disp->Close();
    handle = disp->Open();
    assert(handle == 1);
    assert(disp->RegisterBuffers(port, 0, addrs, 2, &attr) == 0);
    // Even if the new session sets buffer_labels[0] = 1 and old tick 50 finishes, the old
    // deferred flip (`404`) MUST be discarded and its prepared frame recycled!
    __atomic_store_n(&port->buffer_labels[0], 1ull, __ATOMIC_RELEASE);
    g_mock.CompleteUpToTick(50u);

    {
        std::unique_lock lk{g_mock.mutex};
        assert(g_mock.cv.wait_for(
            lk, std::chrono::milliseconds(500),
            [] { return g_mock.dropped_recycle_calls.load(std::memory_order_acquire) >= 1u; }));
    }
    assert(!disp->HasPendingDeferredFlips());
    {
        std::scoped_lock lk{port->status_mutex};
        assert(port->flip_status.count == 0u);
        assert(port->flip_status.flip_pending_num == 0);
    }

    // 2. Defer a flip on buf 1 (`label == 0`), then UnregisterBuffers + RegisterBuffers on same
    //    open port (`buffer_generations` guard)!
    g_mock.current_tick.store(51u, std::memory_order_release);
    __atomic_store_n(&port->buffer_labels[1], 0ull, __ATOMIC_RELEASE);
    assert(BbVideoOut::sceVideoOutSubmitEopFlip(handle, 1, 0, 405, nullptr) == 0);
    BbIrq::Raise(BbIrq::Line::GfxFlip);
    assert(disp->HasPendingDeferredFlips());

    assert(disp->UnregisterBuffers(port, 0) == 0);
    assert(disp->RegisterBuffers(port, 0, addrs, 2, &attr) == 0);
    __atomic_store_n(&port->buffer_labels[1], 1ull, __ATOMIC_RELEASE);
    g_mock.CompleteUpToTick(51u);

    {
        std::unique_lock lk{g_mock.mutex};
        assert(g_mock.cv.wait_for(
            lk, std::chrono::milliseconds(500),
            [] { return g_mock.dropped_recycle_calls.load(std::memory_order_acquire) >= 2u; }));
    }
    assert(!disp->HasPendingDeferredFlips());
    {
        std::scoped_lock lk{port->status_mutex};
        assert(port->flip_status.count == 0u);
    }

    // 3. Fresh valid flip (`505`) on the re-registered port succeeds cleanly!
    __atomic_store_n(&port->buffer_labels[1], 1ull, __ATOMIC_RELEASE);
    assert(BbVideoOut::sceVideoOutSubmitEopFlip(handle, 1, 0, 505, nullptr) == 0);
    BbIrq::Raise(BbIrq::Line::GfxFlip);
    {
        std::unique_lock lk{g_mock.mutex};
        assert(g_mock.cv.wait_for(lk, std::chrono::milliseconds(500),
                                  [] { return g_mock.presented_snapshots.size() == 1u; }));
        assert(g_mock.presented_snapshots[0] == 0x5005u);
    }
    WaitFlipCount(port, 1u);
    {
        std::scoped_lock lk{port->status_mutex};
        assert(port->flip_status.count == 1u);
        assert(port->flip_status.flip_arg == 505);
    }

    BbVideoOut::ShutdownLib();
    SetEnvSwitch("BB_VO_FLIP_DEFER_LABEL_WAIT", nullptr);
}

} // namespace

int main() {
    TestPart1EnvAndBatching();
    TestPart2FastPathSynchronous();
    TestPart2DeferredNonBlockingAndSnapshotOrder();
    TestPart2StrictFifoOrdering();
    TestPart2CloseReopenAndBufferGenerationGuards();
    std::printf("wave9a-eop-flip-latency-test: all 5 suites passed\n");
    return 0;
}
