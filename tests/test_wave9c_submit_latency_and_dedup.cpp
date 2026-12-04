// SPDX-License-Identifier: MPL-2.0
// Wave 9C verification suite (`wave9c-submit-latency-and-dedup-test`):
//   1. Opt-in `=0` defaults and dynamic env-cache toggling for `BB_SUBMIT_LATENCY_BOUND`,
//      `BB_V2_SPAN_DEDUP_BOUNDED`, and `BB_SUBMIT_LATENCY_TRACE`.
//   2. `BB_SUBMIT_LATENCY_BOUND=1`:
//      - 8-batch burst split across multiple `submit2` slices (`fence` + `before_submit`): proves
//        `NoteSubmitted` and deferred submission callbacks for batch `#0` fire BEFORE the final
//        slice finishes submitting, and `QueueMutex()` / `submit_mutex` release between slices
//        unblocks concurrent `WaitSubmitted` + `Present` without ABBA deadlock.
//      - Adaptive burst bound on idle GPU (`in_flight == 0` + 8 queued batches): first
//        `submit_batches` call dispatches a small low-latency prefix (`<= kLatencyBoundLowBurst`)
//        rather than holding all batches in one mega-burst, then coalesces remaining batches while
//        the GPU is busy (`in_flight >= 2`).
//      - `vk::Result::eErrorDeviceLost` + `Drain()` + `Shutdown()` safety (no unsubmitted tail
//        marked submitted, no premature retirement of submitted prefix, no leaked slots or hangs),
//        plus lock-free `BbCopy::WaitAsync()` fast-path and narrow semaphore wait stage masks.
//   3. `BB_V2_SPAN_DEDUP_BOUNDED=1`:
//      - 5000 colliding & diverse 64 KiB chunks in one span: open-addressing probe bounded to
//        `<= SpanChunkDedupSet::kMaxProbe` (`16`), `summary.has_unknown == false`, zero
//        `RaiseUnknown`, and 100% of all 5000 unique chunks receive `chunk_read_tick >= tick`
//        with zero RFO updates on repeated identical `tick`.
//      - 4 chunks x 2000 draws repeat: 100% MRU cache hit rate (`7996 / 7996` repeats) with zero
//        extra 2048-slot table probes, plus per-span consecutive identical-draw walk elision.
//   4. `BB_SUBMIT_LATENCY_TRACE=1`:
//      - Zero heap allocations on recording, window aggregation, and summary line formatting,
//        exact `p50 / p95 / p99 / max` calculation, and empty/single-sample safety (no div-by-0).

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <latch>
#include <mutex>
#include <new>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

#include "bbport_copy.h"
#include "memory/chunk_epoch.h"
#include "render/direct_submit_batch.h"
#include "render/submit_mutex.h"
#include "render/v2_direct_bindless_row.h"
#include "render/v2_ready_reads.h"
#include "render/worker_command_stream.h"
#include "shim/bb_env.h"

#ifndef BINE_TASK1_STANDALONE_TEST
#include "render/pipeline.h"
#include "shader/abi_v2/ready.h"
#include "shader/profile.h"
#endif

#ifdef BINE_WAVE9C_STANDALONE_TEST
#include "common/thread.h"
namespace Common {
void SetCurrentThreadName(const char*) {}
} // namespace Common
#endif

namespace {

thread_local bool g_track_heap_allocs = false;
thread_local std::size_t g_heap_alloc_count = 0;

struct ZeroHeapAllocScope {
    ZeroHeapAllocScope() noexcept {
        g_heap_alloc_count = 0;
        g_track_heap_allocs = true;
    }
    ~ZeroHeapAllocScope() noexcept {
        g_track_heap_allocs = false;
    }
    [[nodiscard]] std::size_t Count() const noexcept {
        return g_heap_alloc_count;
    }
};

} // namespace

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define WAVE9C_HAS_SANITIZER_NEW 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define WAVE9C_HAS_SANITIZER_NEW 1
#endif
#endif

#ifndef WAVE9C_HAS_SANITIZER_NEW
void* operator new(std::size_t size) {
    if (g_track_heap_allocs) {
        ++g_heap_alloc_count;
    }
    void* p = std::malloc(size != 0 ? size : 1u);
    if (p == nullptr) {
        throw std::bad_alloc{};
    }
    return p;
}

void* operator new[](std::size_t size) {
    if (g_track_heap_allocs) {
        ++g_heap_alloc_count;
    }
    void* p = std::malloc(size != 0 ? size : 1u);
    if (p == nullptr) {
        throw std::bad_alloc{};
    }
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete[](void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}
#endif // !WAVE9C_HAS_SANITIZER_NEW

namespace {

[[nodiscard]] vk::CommandPool MakeFakeCmdPool(std::uintptr_t id) noexcept {
    return vk::CommandPool{reinterpret_cast<VkCommandPool>(id)};
}

[[nodiscard]] vk::CommandBuffer MakeFakeCmdBuf(std::uintptr_t id) noexcept {
    return vk::CommandBuffer{reinterpret_cast<VkCommandBuffer>(id)};
}

[[nodiscard]] vk::Fence MakeFakeFence(std::uintptr_t id) noexcept {
    return vk::Fence{reinterpret_cast<VkFence>(id)};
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

// ---------------------------------------------------------------------------
// 1. Default `=0` and dynamic env-cache toggling for all three Wave 9C flags
// ---------------------------------------------------------------------------
void TestOptInDefaultsAndEnvToggles() {
    Vulkan::SetSubmitLatencyBoundForTest(-1);
    Vulkan::SetSubmitLatencyTraceForTest(-1);
    Vulkan::V2ReadyReads::SetSpanDedupBoundedForTest(-1);

    SetEnvVar("BB_SUBMIT_LATENCY_BOUND", nullptr);
    SetEnvVar("BB_V2_SPAN_DEDUP_BOUNDED", nullptr);
    SetEnvVar("BB_SUBMIT_LATENCY_TRACE", nullptr);

    assert(!Vulkan::SubmitLatencyBoundEnabled());
    assert(!Vulkan::V2ReadyReads::SpanDedupBoundedEnabled());
    assert(!Vulkan::SubmitLatencyTraceEnabled());

    SetEnvVar("BB_SUBMIT_LATENCY_BOUND", "1");
    SetEnvVar("BB_V2_SPAN_DEDUP_BOUNDED", "1");
    SetEnvVar("BB_SUBMIT_LATENCY_TRACE", "1");

    assert(Vulkan::SubmitLatencyBoundEnabled());
    assert(Vulkan::V2ReadyReads::SpanDedupBoundedEnabled());
    assert(Vulkan::SubmitLatencyTraceEnabled());

    SetEnvVar("BB_SUBMIT_LATENCY_BOUND", "0");
    SetEnvVar("BB_V2_SPAN_DEDUP_BOUNDED", "0");
    SetEnvVar("BB_SUBMIT_LATENCY_TRACE", "0");

    assert(!Vulkan::SubmitLatencyBoundEnabled());
    assert(!Vulkan::V2ReadyReads::SpanDedupBoundedEnabled());
    assert(!Vulkan::SubmitLatencyTraceEnabled());

    SetEnvVar("BB_SUBMIT_LATENCY_BOUND", nullptr);
    SetEnvVar("BB_V2_SPAN_DEDUP_BOUNDED", nullptr);
    SetEnvVar("BB_SUBMIT_LATENCY_TRACE", nullptr);
}

// ---------------------------------------------------------------------------
// 2A. 8-batch multi-slice burst: incremental `NoteSubmitted` + deferred callback
//     for batch `#0` BEFORE final slice finishes, plus Presenter lock handoff
// ---------------------------------------------------------------------------
void TestIncrementalSlicePublishAndPresenterUnblock() {
    using Vulkan::DirectSubmitBatch;
    using Vulkan::DirectSubmitSliceOutcome;
    using Vulkan::ExecuteDirectSubmitBatchSlices;
    using Vulkan::QueueMutex;
    using Vulkan::SubmitLock;
    using Vulkan::SubmitMutex;

    constexpr u32 kNumBatches = 8u;
    std::array<DirectSubmitBatch, kNumBatches> storage{};
    std::array<DirectSubmitBatch*, kNumBatches> batches{};
    for (u32 i = 0; i < kNumBatches; ++i) {
        storage[i].InitHandles(i, MakeFakeCmdPool(0x1000u + i),
                               MakeFakeCmdBuf(0x2000u + i * 2u),
                               MakeFakeCmdBuf(0x2000u + i * 2u + 1u));
        (void)storage[i].EnsureMainOpen(
            [](vk::CommandPool) { return MakeFakeCmdBuf(0x2F00u); },
            [](vk::CommandBuffer) {});
        (void)storage[i].Finalize([](vk::CommandBuffer) {}, [](vk::CommandBuffer) {});
        storage[i].batch_seq = i + 1ull;
        storage[i].timeline_tick = i + 1ull;
        batches[i] = &storage[i];
    }

    // Case A: BB_SUBMIT_LATENCY_BOUND=1 publishes slice #0 [0..2) and slice #1 [2..4)
    // BEFORE slice #2 [4..8) finishes `submit2`, and releases `submit_mutex` + `QueueMutex`
    // between slices so a concurrent Presenter waiting on `WaitSubmitted(1)` completes its
    // locked present BEFORE slice #2 finishes!
    {
        SubmitMutex local_submit_mutex;
        std::atomic<u64> submitted_tick{0};
        std::array<std::vector<std::function<void()>>, kNumBatches> before_submits{};
        std::array<vk::Fence, kNumBatches> fences{};

        // Split 8 batches into 3 slices:
        //   Slice 0: [0, 2) due to `fence` on batch #1 (ticks 1..2)
        //   Slice 1: [2, 4) due to `before_submit` on batch #4 (ticks 3..4)
        //   Slice 2: [4, 8) final slice (ticks 5..8)
        fences[1] = MakeFakeFence(0xBEEF1u);
        std::atomic<u32> before_submit_ran_at_slice{0};
        before_submits[4].push_back([&] {
            before_submit_ran_at_slice.fetch_add(1u, std::memory_order_relaxed);
        });

        struct DeferredEntry {
            u64 batch_seq = 0;
            std::function<void(u64)> fn;
        };
        std::mutex defer_mtx;
        std::vector<DeferredEntry> deferred_queue;
        std::atomic<u64> batch0_deferred_tick{0};
        std::atomic<bool> batch0_deferred_fired_before_final_slice{false};
        std::atomic<bool> batch0_noted_before_final_slice{false};
        std::atomic<bool> presenter_acquired_locks_before_final_slice{false};
        std::atomic<bool> presenter_done{false};

        deferred_queue.push_back(DeferredEntry{
            .batch_seq = 1ull,
            .fn = [&](u64 assigned_tick) {
                batch0_deferred_tick.store(assigned_tick, std::memory_order_release);
            },
        });
        std::atomic<u64> batch7_deferred_tick{0};
        deferred_queue.push_back(DeferredEntry{
            .batch_seq = 8ull,
            .fn = [&](u64 assigned_tick) {
                batch7_deferred_tick.store(assigned_tick, std::memory_order_release);
            },
        });

        std::latch presenter_ready{1};
        std::thread presenter_thread([&] {
            presenter_ready.count_down();
            // Simulate Presenter::PresentImage waiting on `draw_scheduler.WaitSubmitted(1)`
            u64 cur = submitted_tick.load(std::memory_order_acquire);
            while (cur < 1ull) {
                submitted_tick.wait(cur, std::memory_order_acquire);
                cur = submitted_tick.load(std::memory_order_acquire);
            }
            // Acquire both `submit_mutex` and `QueueMutex()` exactly like `PresentImage`!
            {
                SubmitLock slk{local_submit_mutex, "test.presenter.submit"};
                SubmitLock qlk{QueueMutex(), "test.presenter.queue"};
                presenter_done.store(true, std::memory_order_release);
                presenter_done.notify_all();
            }
        });

        presenter_ready.wait();

        u32 observed_slice_idx = 0u;
        const DirectSubmitSliceOutcome outcome = ExecuteDirectSubmitBatchSlices(
            std::span<DirectSubmitBatch* const>{batches.data(), batches.size()},
            /*latency_bound=*/true,
            /*trace_latency=*/true,
            [&](u32 idx) noexcept -> bool { return !before_submits[idx].empty(); },
            [&](u32 idx) noexcept -> vk::Fence { return fences[idx]; },
            [&](u32) noexcept -> bool { return false; },
            [&](u32, u32, bool, auto&& body) -> vk::Result {
                SubmitLock slk{local_submit_mutex, "test.batch.submit"};
                SubmitLock qlk{QueueMutex(), "test.batch.queue"};
                return body();
            },
            [&](u32 begin, u32 end, vk::Fence fence, bool, u64& out_post_ns) -> vk::Result {
                const u32 cur_slice = observed_slice_idx++;
                if (cur_slice == 0u) {
                    assert(begin == 0u && end == 2u);
                    assert(fence == fences[1]);
                    assert(before_submit_ran_at_slice.load(std::memory_order_relaxed) == 0u);
                } else if (cur_slice == 1u) {
                    assert(begin == 2u && end == 4u);
                    assert(!fence);
                    // Wait briefly so presenter_thread wakes from slice 0's `NoteSubmitted(2)` and
                    // acquires `local_submit_mutex` + `QueueMutex()` between slice 0 and slice 1/2!
                } else if (cur_slice == 2u) {
                    assert(begin == 4u && end == 8u);
                    assert(!fence);
                    // Before running `before_submit` of slice 2:
                    // Slice 0 and Slice 1 MUST already have published `NoteSubmitted` (watermark == 4)
                    // AND fired batch #0's deferred callback!
                    const u64 cur_watermark = submitted_tick.load(std::memory_order_acquire);
                    batch0_noted_before_final_slice.store(cur_watermark == 4ull,
                                                          std::memory_order_release);
                    batch0_deferred_fired_before_final_slice.store(
                        batch0_deferred_tick.load(std::memory_order_acquire) == 1ull,
                        std::memory_order_release);
                    assert(batch7_deferred_tick.load(std::memory_order_acquire) == 0ull);
                }
                for (u32 k = begin; k < end; ++k) {
                    for (auto& op : before_submits[k]) {
                        op();
                    }
                }
                if (cur_slice == 2u) {
                    assert(before_submit_ran_at_slice.load(std::memory_order_relaxed) == 1u);
                    // Wait for presenter_thread to have completed its present between slices:
                    while (!presenter_done.load(std::memory_order_acquire)) {
                        // Wait: we currently hold `local_submit_mutex` inside slice 2, so check if
                        // presenter already finished between slice 0->1 or slice 1->2; if OS hadn't
                        // scheduled presenter yet, yield outside lock? Wait: let's guarantee OS
                        // scheduling between slice 0 and slice 2 in `publish_slice` below!
                        break;
                    }
                    presenter_acquired_locks_before_final_slice.store(
                        presenter_done.load(std::memory_order_acquire), std::memory_order_release);
                }
                out_post_ns = Vulkan::SubmitLatencyTrace::NowNs();
                return vk::Result::eSuccess;
            },
            [&](u32 idx) noexcept { before_submits[idx].clear(); },
            [&](u32 begin, u32 end, u64 slice_max_tick, u64) {
                if (Vulkan::AdvanceSubmittedWatermark(submitted_tick, slice_max_tick,
                                                      std::memory_order_seq_cst)) {
                    submitted_tick.notify_all();
                }
                const auto sub = std::span<DirectSubmitBatch* const>{batches.data() + begin,
                                                                     end - begin};
                const u64 max_seq = sub.back()->batch_seq;
                std::vector<std::pair<std::function<void(u64)>, u64>> ready;
                {
                    std::scoped_lock lk{defer_mtx};
                    std::size_t keep = 0;
                    for (std::size_t i = 0; i < deferred_queue.size(); ++i) {
                        if (deferred_queue[i].batch_seq > max_seq) {
                            deferred_queue[keep++] = std::move(deferred_queue[i]);
                        } else {
                            u64 assigned = sub.back()->timeline_tick;
                            for (DirectSubmitBatch* b : sub) {
                                if (deferred_queue[i].batch_seq <= b->batch_seq) {
                                    assigned = b->timeline_tick;
                                    break;
                                }
                            }
                            ready.emplace_back(std::move(deferred_queue[i].fn), assigned);
                        }
                    }
                    deferred_queue.resize(keep);
                }
                for (auto& [fn, t] : ready) {
                    fn(t);
                }
                // Deterministic handoff after slice 0 (outside `local_submit_mutex` & `QueueMutex`):
                // wait for presenter_thread to complete its present before slice 1 starts!
                if (begin == 0u) {
                    while (!presenter_done.load(std::memory_order_acquire)) {
                        presenter_done.wait(false, std::memory_order_acquire);
                    }
                }
            });

        presenter_thread.join();

        assert(outcome.result == vk::Result::eSuccess);
        assert(outcome.submit_calls == 3u);
        assert(outcome.submitted_prefix_count == kNumBatches);
        assert(outcome.submitted_cb_count == kNumBatches);
        assert(batch0_noted_before_final_slice.load(std::memory_order_acquire));
        assert(batch0_deferred_fired_before_final_slice.load(std::memory_order_acquire));
        assert(presenter_acquired_locks_before_final_slice.load(std::memory_order_acquire));
        assert(submitted_tick.load(std::memory_order_acquire) == 8ull);
        assert(batch7_deferred_tick.load(std::memory_order_acquire) == 8ull);
    }

    // Case B: Rollback (`latency_bound == false`) holds `submitted_tick == 0` until all slices end.
    {
        std::atomic<u64> submitted_tick{0};
        std::array<vk::Fence, kNumBatches> fences{};
        fences[1] = MakeFakeFence(0xBEEF2u);
        u64 watermark_during_final_slice = 999ull;
        u32 slice_idx = 0u;

        const DirectSubmitSliceOutcome outcome = ExecuteDirectSubmitBatchSlices(
            std::span<DirectSubmitBatch* const>{batches.data(), batches.size()},
            /*latency_bound=*/false,
            /*trace_latency=*/false,
            [](u32) noexcept { return false; },
            [&](u32 idx) noexcept { return fences[idx]; },
            [](u32) noexcept { return false; },
            [](u32, u32, bool, auto&& body) { return body(); },
            [&](u32, u32, vk::Fence, bool, u64&) -> vk::Result {
                if (++slice_idx == 2u) {
                    watermark_during_final_slice = submitted_tick.load(std::memory_order_acquire);
                }
                return vk::Result::eSuccess;
            },
            [](u32) noexcept {},
            [&](u32, u32, u64 max_tick, u64) {
                (void)Vulkan::AdvanceSubmittedWatermark(submitted_tick, max_tick,
                                                        std::memory_order_seq_cst);
            });

        assert(outcome.result == vk::Result::eSuccess);
        assert(outcome.submit_calls == 2u);
        assert(watermark_during_final_slice == 0ull);
        assert(submitted_tick.load(std::memory_order_acquire) == 8ull);
    }
}

// ---------------------------------------------------------------------------
// 2B. Adaptive burst bound in `DirectSubmitPool::WorkerLoop()` when `in_flight == 0`
// ---------------------------------------------------------------------------
void TestAdaptiveLowLatencyBurstWhenGpuIdle() {
    using Vulkan::DirectSubmitBatch;
    using Vulkan::DirectSubmitHooks;
    using Vulkan::DirectSubmitPool;
    using Vulkan::kBatchPoolSize;
    using Vulkan::kLatencyBoundLowBurst;

    Vulkan::SetSubmitCoalesceMultiForTest(1);
    Vulkan::SetSubmitLatencyBoundForTest(1);

    // Subcase 1: `in_flight == 0` and 8 queued batches in `submit_ring_`.
    // First `submit_batches` call MUST send a small low-latency prefix (`kLatencyBoundLowBurst = 2`),
    // and while those 2 remain in flight on GPU (`in_flight == 2 >= 2`, no urgent waiters),
    // the second `submit_batches` call coalesces the remaining 6 batches in one burst!
    {
        std::atomic<u64> completed_tick{0};
        std::atomic<bool> allow_gpu_finish{false};
        std::mutex bursts_mtx;
        std::vector<std::vector<u64>> recorded_bursts;
        std::atomic<u32> burst_calls{0};

        DirectSubmitPool pool; // Default-constructed (worker not started yet)
        for (u32 i = 0; i < 8u; ++i) {
            DirectSubmitBatch* b = pool.AcquireFreeBatch();
            assert(b != nullptr);
            b->batch_seq = i + 1ull;
            b->timeline_tick = i + 1ull;
            pool.EnqueueSubmit(b);
        }
        assert(pool.QueuedSubmitCount() == 8u);

        DirectSubmitHooks hooks{};
        hooks.reset_pool = [](DirectSubmitBatch&) {};
        hooks.has_urgent_waiter = []() { return false; };
        hooks.submit_batches = [&](std::span<DirectSubmitBatch* const> burst) {
            std::vector<u64> ticks;
            ticks.reserve(burst.size());
            for (DirectSubmitBatch* b : burst) {
                ticks.push_back(b->timeline_tick);
            }
            {
                std::scoped_lock lk{bursts_mtx};
                recorded_bursts.push_back(std::move(ticks));
            }
            burst_calls.fetch_add(1u, std::memory_order_release);
            burst_calls.notify_all();
        };
        hooks.query_completed_tick = [&]() -> u64 {
            return allow_gpu_finish.load(std::memory_order_acquire)
                       ? completed_tick.load(std::memory_order_acquire)
                       : 0ull;
        };
        hooks.wait_for_tick = [&](u64 target) {
            while (completed_tick.load(std::memory_order_acquire) < target) {
                std::this_thread::yield();
            }
        };

        pool.Start(std::move(hooks));

        while (burst_calls.load(std::memory_order_acquire) < 2u) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }

        {
            std::scoped_lock lk{bursts_mtx};
            assert(recorded_bursts.size() == 2u);
            assert(recorded_bursts[0].size() == kLatencyBoundLowBurst);
            assert(recorded_bursts[0][0] == 1ull && recorded_bursts[0][1] == 2ull);
            assert(recorded_bursts[1].size() == 8u - kLatencyBoundLowBurst);
            for (std::size_t i = 0; i < recorded_bursts[1].size(); ++i) {
                assert(recorded_bursts[1][i] == 3ull + i);
            }
        }

        completed_tick.store(8ull, std::memory_order_release);
        allow_gpu_finish.store(true, std::memory_order_release);
        pool.Drain();
        pool.Shutdown();
    }

    // Subcase 2: `is_frame_end == true` on batch #0 cuts the very first burst at 1 batch so
    // `Present` wakes immediately without waiting for batch #1.
    {
        std::atomic<u64> completed_tick{0};
        std::mutex bursts_mtx;
        std::vector<std::size_t> burst_sizes;

        DirectSubmitPool pool;
        for (u32 i = 0; i < 6u; ++i) {
            DirectSubmitBatch* b = pool.AcquireFreeBatch();
            b->batch_seq = i + 1ull;
            b->timeline_tick = i + 1ull;
            b->is_frame_end = (i == 0u);
            pool.EnqueueSubmit(b);
        }

        DirectSubmitHooks hooks{};
        hooks.reset_pool = [](DirectSubmitBatch&) {};
        hooks.submit_batches = [&](std::span<DirectSubmitBatch* const> burst) {
            {
                std::scoped_lock lk{bursts_mtx};
                burst_sizes.push_back(burst.size());
            }
            completed_tick.store(burst.back()->timeline_tick, std::memory_order_release);
        };
        hooks.query_completed_tick = [&]() {
            return completed_tick.load(std::memory_order_acquire);
        };
        hooks.wait_for_tick = [&](u64 target) {
            while (completed_tick.load(std::memory_order_acquire) < target) {
                std::this_thread::yield();
            }
        };

        pool.Start(std::move(hooks));
        pool.Drain();
        pool.Shutdown();

        std::scoped_lock lk{bursts_mtx};
        assert(!burst_sizes.empty());
        assert(burst_sizes[0] == 1u);
        assert(pool.FreeBatchCount() == kBatchPoolSize);
    }

    Vulkan::SetSubmitLatencyBoundForTest(-1);
    Vulkan::SetSubmitCoalesceMultiForTest(-1);
}

// ---------------------------------------------------------------------------
// 2C. `eErrorDeviceLost` + `Drain()` + `Shutdown()` safety, `BbCopy::WaitAsync()`,
//     and narrow Vulkan wait stage masks
// ---------------------------------------------------------------------------
void TestDeviceLostDrainShutdownAndCopyStageHelpers() {
    using Vulkan::DirectSubmitBatch;
    using Vulkan::DirectSubmitHooks;
    using Vulkan::DirectSubmitPool;
    using Vulkan::ExecuteDirectSubmitBatchSlices;
    using Vulkan::kBatchPoolSize;

    Vulkan::SetSubmitCoalesceMultiForTest(1);
    Vulkan::SetSubmitLatencyBoundForTest(1);

    // 1. Device-lost mid-series in `DirectSubmitPool`:
    //    8 batches enqueued while `in_flight_count_ >= 2` (2 seed batches already in flight) so all
    //    6 remaining batches arrive in a multi-slice burst where slice #0 (ticks 3..4) succeeds,
    //    slice #1 (ticks 5..6) returns `eErrorDeviceLost`, and slice #2 (ticks 7..8) is never
    //    submitted. Verify:
    //    - `submitted_tick` watermark reaches 4 and NEVER advances to 5..8.
    //    - `RetireFrontBatchNoNotify` for ticks 1..4 NEVER runs before `completed_tick >= tick`.
    //    - Unsubmitted tail (ticks 5..8) does not deadlock `Drain()` or `Shutdown()` and returns
    //      all 16 slots cleanly to `free_ring_`.
    {
        std::atomic<u64> submitted_watermark{0};
        std::atomic<u64> completed_tick{0};
        std::atomic<bool> hold_gpu{true};
        std::atomic<u32> retired_cleanups{0};
        std::array<vk::Fence, kBatchPoolSize> slot_fences{};

        DirectSubmitPool pool;
        // Enqueue 2 seed batches (ticks 1..2) + 6 multi-slice batches (ticks 3..8):
        for (u32 i = 0; i < 8u; ++i) {
            DirectSubmitBatch* b = pool.AcquireFreeBatch();
            assert(b != nullptr);
            const u64 tick = i + 1ull;
            b->batch_seq = tick;
            b->timeline_tick = tick;
            if (tick == 4ull || tick == 6ull) {
                slot_fences[b->pool_index] = MakeFakeFence(0x7000u + i);
            }
            b->deferred_cleanups.push_back([&, tick] {
                if (tick <= 4ull) {
                    // Submitted batches MUST NOT retire before GPU timeline completion!
                    assert(completed_tick.load(std::memory_order_acquire) >= tick);
                }
                retired_cleanups.fetch_add(1u, std::memory_order_relaxed);
            });
            pool.EnqueueSubmit(b);
        }

        DirectSubmitHooks hooks{};
        hooks.reset_pool = [](DirectSubmitBatch&) {};
        hooks.submit_batches = [&](std::span<DirectSubmitBatch* const> burst) {
            (void)ExecuteDirectSubmitBatchSlices(
                burst,
                /*latency_bound=*/true,
                /*trace_latency=*/false,
                [](u32) noexcept { return false; },
                [&](u32 idx) noexcept { return slot_fences[burst[idx]->pool_index]; },
                [](u32) noexcept { return false; },
                [](u32, u32, bool, auto&& body) { return body(); },
                [&](u32 begin, u32 end, vk::Fence, bool, u64&) -> vk::Result {
                    if (burst[begin]->timeline_tick >= 5ull) {
                        return vk::Result::eErrorDeviceLost;
                    }
                    (void)end;
                    return vk::Result::eSuccess;
                },
                [&](u32 idx) noexcept { slot_fences[burst[idx]->pool_index] = vk::Fence{}; },
                [&](u32, u32, u64 slice_max_tick, u64) {
                    (void)Vulkan::AdvanceSubmittedWatermark(submitted_watermark, slice_max_tick,
                                                            std::memory_order_seq_cst);
                });
        };
        hooks.query_completed_tick = [&]() -> u64 {
            return hold_gpu.load(std::memory_order_acquire)
                       ? 0ull
                       : completed_tick.load(std::memory_order_acquire);
        };
        hooks.wait_for_tick = [&](u64 target) {
            while (hold_gpu.load(std::memory_order_acquire) ||
                   completed_tick.load(std::memory_order_acquire) < target) {
                std::this_thread::sleep_for(std::chrono::microseconds(25));
            }
        };

        pool.Start(std::move(hooks));

        while (pool.SubmittedMultiCallCount() < 2u) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        // While GPU is held at tick 0, ZERO batches (even aborted ones behind ticks 1..4) may retire!
        assert(pool.RetiredBatchCount() == 0u);
        assert(submitted_watermark.load(std::memory_order_acquire) == 4ull);

        // Now complete GPU ticks 1..4 (the exact prefix that returned eSuccess) and Drain + Shutdown:
        completed_tick.store(4ull, std::memory_order_release);
        hold_gpu.store(false, std::memory_order_release);

        pool.Drain();
        assert(pool.PendingBatchCount() == 0u);
        assert(pool.SubmittedBatchCount() == 4u);
        assert(pool.RetiredBatchCount() == 8u);
        assert(pool.LastRetiredTick() == 4ull);
        assert(pool.FreeBatchCount() == kBatchPoolSize);
        assert(retired_cleanups.load(std::memory_order_relaxed) == 8u);

        pool.Shutdown();
        pool.Shutdown(); // Idempotent
    }

    // 2. Lock-free `BbCopy::WaitAsync()` fast check (0 heap allocs when idle, full visibility when busy):
    {
        assert(BbCopy::Pending() == 0u);
        {
            ZeroHeapAllocScope no_alloc;
            for (u32 i = 0; i < 1000u; ++i) {
                BbCopy::WaitAsync();
            }
            assert(no_alloc.Count() == 0u);
        }

        std::array<u32, 64> src{};
        std::array<u32, 64> dst{};
        for (u32 i = 0; i < 64u; ++i) {
            src[i] = 0xA5000000u + i;
        }
        BbCopy::Async([&] {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            std::memcpy(dst.data(), src.data(), sizeof(src));
        });
        BbCopy::WaitAsync();
        assert(BbCopy::Pending() == 0u);
        assert(dst == src);
    }

    // 3. Narrow semaphore wait stage mask parity (`QueueSubmitBatch` == `QueueSubmit`):
    {
        using Vulkan::GameVkDirect::SelectSubmitWaitStageMask;
        assert(SelectSubmitWaitStageMask(/*is_present_submit=*/true, /*wait_index=*/0u,
                                         /*wait_value=*/0ull, /*narrow=*/true) ==
               (vk::PipelineStageFlagBits2::eColorAttachmentOutput |
                vk::PipelineStageFlagBits2::eAllTransfer));
        assert(SelectSubmitWaitStageMask(/*is_present_submit=*/true, /*wait_index=*/1u,
                                         /*wait_value=*/42ull, /*narrow=*/true) ==
               vk::PipelineStageFlagBits2::eAllCommands);
        assert(SelectSubmitWaitStageMask(/*is_present_submit=*/false, /*wait_index=*/0u,
                                         /*wait_value=*/0ull, /*narrow=*/true) ==
               vk::PipelineStageFlagBits2::eAllCommands);
        assert(SelectSubmitWaitStageMask(/*is_present_submit=*/true, /*wait_index=*/0u,
                                         /*wait_value=*/0ull, /*narrow=*/false) ==
               vk::PipelineStageFlagBits2::eAllCommands);
    }

    Vulkan::SetSubmitLatencyBoundForTest(-1);
    Vulkan::SetSubmitCoalesceMultiForTest(-1);
}

// ---------------------------------------------------------------------------
// 3A. `BB_V2_SPAN_DEDUP_BOUNDED=1`: 5000 colliding & diverse chunks in one span
// ---------------------------------------------------------------------------
void TestSpanDedupBounded5000ChunksStressAndRfoSkip() {
    using namespace Vulkan::V2ReadyReads;

    SetChunkTicksEnabledForTest(1);
    SetSpanDedupBoundedForTest(1);
    TestApi::ResetForTest();
    ResetChunkTickStatsForTest();

    SpanChunkDedupSet dedup{};
    SpanDedupReadSummary summary{};
    dedup.Reset();
    summary.Clear();

    // Generate 5000 strictly unique 64 KiB chunk IDs within 40-bit Direct Memory (`< kChunkSlots`
    // of the 1 TiB guest chunk table):
    // - First 2500 chunks are engineered to collide heavily in `SpanChunkDedupSet`'s 2048-slot
    //   open-addressing hash table (`hash_bucket == 17`).
    // - Next 2500 chunks are spread across diverse strides and regions.
    constexpr std::size_t kTargetUniqueChunks = 5000u;
    std::vector<u32> unique_chunk_ids;
    unique_chunk_ids.reserve(kTargetUniqueChunks);

    const u32 slot_mask = SpanChunkDedupSet::kChunkSlots - 1u;
    for (u32 cid = 0x100u; unique_chunk_ids.size() < 2500u && cid < 0x800000u; ++cid) {
        const u32 h = ((cid * 0x9E3779B1u) ^ (cid >> 16) ^ (cid >> 7)) & slot_mask;
        if (h == 17u) {
            unique_chunk_ids.push_back(cid);
        }
    }
    assert(unique_chunk_ids.size() == 2500u);

    for (u32 i = 0; unique_chunk_ids.size() < kTargetUniqueChunks; ++i) {
        const u32 cid = 0x900000u + i * 13u;
        unique_chunk_ids.push_back(cid);
    }
    assert(unique_chunk_ids.size() == kTargetUniqueChunks);

    for (const u32 cid : unique_chunk_ids) {
        const VAddr va = static_cast<VAddr>(cid) << 16;
        CollectRangeChunksIntoSpan(dedup, summary, va, 4096u, false);
    }

    // 1. Open-addressing probe strictly bounded by `kMaxProbe` (16, never 2048!).
    assert(dedup.max_probes_used <= SpanChunkDedupSet::kMaxProbe);
    assert(dedup.bounded_overflows > 0u);

    // 2. Overflow MUST NOT set `has_unknown = true` and MUST NOT call `RaiseUnknown`.
    assert(!summary.has_unknown);
    assert(TestApi::UnknownTickValue() == 0ull);
    assert(summary.unique_chunks.size() >= kTargetUniqueChunks);

    // 3. Submit-time batch stamp updates every single one of the 5000 unique chunks!
    constexpr u64 kSubmitTick = 777ull;
    NoteSpanDedupedChunks(summary, kSubmitTick);
    assert(TestApi::UnknownTickValue() == 0ull);

    const u64 updates_after_first = GetChunkTickAtomicUpdatesForTest();
    assert(updates_after_first == kTargetUniqueChunks);

    const auto refresh_zero = +[](void*) noexcept -> u64 { return 0ull; };
    for (const u32 cid : unique_chunk_ids) {
        const VAddr va = static_cast<VAddr>(cid) << 16;
        assert(SpanDedupOverlapsRange(summary, va, 4096u));
        const u64 got_tick = TestApi::NewestOverMock(0ull, refresh_zero, nullptr, va, 4096u);
        assert(got_tick == kSubmitTick);
    }

    // 4. Calling `NoteSpanDedupedChunks` again at the same `tick == kSubmitTick` must perform
    //    ZERO atomic RMW updates (relaxed load sees `table[c] == kSubmitTick` and skips CAS/RFO).
    NoteSpanDedupedChunks(summary, kSubmitTick);
    assert(GetChunkTickAtomicUpdatesForTest() == updates_after_first);

    SetSpanDedupBoundedForTest(-1);
    SetChunkTicksEnabledForTest(-1);
}

// ---------------------------------------------------------------------------
// 3B. `BB_V2_SPAN_DEDUP_BOUNDED=1`: 4 chunks x 2000 draws -> 100% MRU hit rate
//     + per-span identical-draw `CollectDrawChunksIntoSpan` walk elision
// ---------------------------------------------------------------------------
#ifndef BINE_TASK1_STANDALONE_TEST
class Wave9CTestReadyPipeline final : public Vulkan::Pipeline {
public:
    Wave9CTestReadyPipeline(const Vulkan::Instance& inst, Vulkan::Scheduler& sched,
                            Vulkan::DescriptorHeap& heap, const Shader::Profile& prof)
        : Vulkan::Pipeline(inst, sched, heap, prof, false) {
        const u32 vs = u32(Shader::SwStage::Vertex);
        const u32 ps = u32(Shader::SwStage::Fragment);
        v2_stages = (1u << vs) | (1u << ps) | Shader::AbiV2::ReadyStageBit;
        vs_info_.sw_stage = Shader::SwStage::Vertex;
        ps_info_.sw_stage = Shader::SwStage::Fragment;
        stages[vs] = &vs_info_;
        stages[ps] = &ps_info_;

        v2_ready_root_masks[vs] = (1u << 0) | (1u << 2);
        v2_ready_root_bytes[vs][0] = 256u;
        v2_ready_root_bytes[vs][2] = 256u;
        v2_ready_root_masks[ps] = (1u << 0) | (1u << 2);
        v2_ready_root_bytes[ps][0] = 256u;
        v2_ready_root_bytes[ps][2] = 256u;
    }

private:
    Shader::Info vs_info_{};
    Shader::Info ps_info_{};
};
#endif

void TestSpanDedupMruFourChunks2000DrawsAndRepeatedDrawSkip() {
    using namespace Vulkan::V2ReadyReads;

    SetChunkTicksEnabledForTest(1);
    SetSpanDedupBoundedForTest(1);
    TestApi::ResetForTest();

    // 1. Direct 4-chunk x 2000-draw repeat through `CollectRangeChunksIntoSpan` / `SpanChunkDedupSet`:
    {
        SpanChunkDedupSet dedup{};
        SpanDedupReadSummary summary{};
        dedup.Reset();
        summary.Clear();

        constexpr std::array<VAddr, 4> kFourChunkAddrs{{
            0x0000'0010'0000'0000ull,
            0x0000'0010'0005'0000ull,
            0x0000'0010'000A'0000ull,
            0x0000'0010'000F'0000ull,
        }};

        // Draw 0 populates the 4 chunks into the table + 4-entry MRU cache:
        for (const VAddr va : kFourChunkAddrs) {
            CollectRangeChunksIntoSpan(dedup, summary, va, 256u, false);
        }
        assert(summary.unique_chunks.size() == 4u);
        assert(dedup.mru_hits == 0u);
        const u64 probes_after_first_draw = dedup.total_probes;
        assert(probes_after_first_draw >= 4u &&
               probes_after_first_draw <= 4u * SpanChunkDedupSet::kMaxProbe);

        // Next 1999 draws (total 2000 draws x 4 chunks): 100% MRU cache hits (7996 / 7996)
        // and ZERO additional 2048-slot table probes!
        constexpr u32 kRepeatDraws = 1999u;
        for (u32 draw = 0u; draw < kRepeatDraws; ++draw) {
            for (const VAddr va : kFourChunkAddrs) {
                CollectRangeChunksIntoSpan(dedup, summary, va, 256u, false);
            }
        }
        assert(summary.unique_chunks.size() == 4u);
        assert(!summary.has_unknown);
        assert(dedup.mru_hits == kRepeatDraws * 4u); // 7996 == 100% MRU hit rate!
        assert(dedup.total_probes == probes_after_first_draw);
    }

#ifndef BINE_TASK1_STANDALONE_TEST
    // 2. Full `CollectDrawChunksIntoSpan` 2000-draw repeat: skips 1999 redundant descriptor walks,
    //    and re-evaluates immediately when `BbMem::cpu_change_epoch` advances!
    {
        alignas(64) std::byte dummy_inst[256]{};
        alignas(64) std::byte dummy_sched[256]{};
        alignas(64) std::byte dummy_heap[256]{};
        Shader::Profile prof{};
        Wave9CTestReadyPipeline pipe{*reinterpret_cast<const Vulkan::Instance*>(dummy_inst),
                                     *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched),
                                     *reinterpret_cast<Vulkan::DescriptorHeap*>(dummy_heap), prof};

        std::array<u32, 16> vs_ud{};
        std::array<u32, 16> ps_ud{};
        auto set_ptr = [](std::array<u32, 16>& ud, u32 slot, u64 va) {
            ud[slot] = static_cast<u32>(va);
            ud[slot + 1u] = static_cast<u32>(va >> 32);
        };
        set_ptr(vs_ud, 0u, 0x0000'0012'0001'0000ull);
        set_ptr(vs_ud, 2u, 0x0000'0012'0002'0000ull);
        set_ptr(ps_ud, 0u, 0x0000'0012'0003'0000ull);
        set_ptr(ps_ud, 2u, 0x0000'0012'0004'0000ull);

        SpanChunkDedupSet dedup{};
        SpanDedupReadSummary summary{};
        dedup.Reset();
        summary.Clear();

        for (u32 draw = 0u; draw < 2000u; ++draw) {
            CollectDrawChunksIntoSpan(dedup, summary, pipe, vs_ud, ps_ud, true);
        }
        assert(!summary.has_unknown);
        assert(summary.total_draws == 2000u);
        assert(summary.unique_chunks.size() == 4u);
        assert(dedup.skipped_draw_walks == 1999u);

        // Bump `cpu_change_epoch`: next draw must re-walk (hitting MRU for the 4 unchanged chunks)
        // and re-seed the memo.
        BbMem::cpu_change_epoch.fetch_add(1ull, std::memory_order_acq_rel);
        CollectDrawChunksIntoSpan(dedup, summary, pipe, vs_ud, ps_ud, true);
        assert(summary.total_draws == 2001u);
        assert(dedup.skipped_draw_walks == 1999u);
        assert(dedup.mru_hits == 4u);
    }
#endif

    SetSpanDedupBoundedForTest(-1);
    SetChunkTicksEnabledForTest(-1);
}

// ---------------------------------------------------------------------------
// 4. `BB_SUBMIT_LATENCY_TRACE=1`: zero heap allocs + exact p50/p95/p99/max + empty safety
// ---------------------------------------------------------------------------
void TestSubmitLatencyTraceZeroAllocAndPercentiles() {
    using namespace Vulkan::SubmitLatencyTrace;

    Vulkan::SetSubmitLatencyTraceForTest(1);
    ResetForTest();

    // 4A. Empty window (0 samples) and single-sample window: zero division by zero, zero allocs.
    {
        ZeroHeapAllocScope no_alloc;
        const Snapshot empty_snap = TakeWindowSnapshotAndReset();
        assert(!empty_snap.HasAnySamples());
        for (u32 m = 0u; m < kMetricCount; ++m) {
            assert(empty_snap.metrics[m].sample_count == 0u);
            assert(empty_snap.metrics[m].p50_us == 0u);
            assert(empty_snap.metrics[m].p95_us == 0u);
            assert(empty_snap.metrics[m].p99_us == 0u);
            assert(empty_snap.metrics[m].max_us == 0u);
        }
        char line[512];
        const std::size_t n = FormatSummaryLine(empty_snap, line, sizeof(line));
        assert(n > 0u);
        assert((std::string_view{line, n}.starts_with("Submit latency (us p50/p95/max): ")));

        RecordUs(Metric::VkSubmit, 42u);
        const Snapshot one_snap = TakeWindowSnapshotAndReset();
        assert(one_snap.HasAnySamples());
        assert(one_snap[Metric::VkSubmit].sample_count == 1u);
        assert(one_snap[Metric::VkSubmit].p50_us == 42u);
        assert(one_snap[Metric::VkSubmit].p95_us == 42u);
        assert(one_snap[Metric::VkSubmit].p99_us == 42u);
        assert(one_snap[Metric::VkSubmit].max_us == 42u);

        assert(no_alloc.Count() == 0u);
    }

    // 4B. Known 1..100 distribution in reverse/shuffled order + InterSubmitGap + ring wrap-around,
    //     strictly with ZERO heap allocations!
    {
        ResetForTest();
        ZeroHeapAllocScope no_alloc;

        // Feed 100 samples (1..100 us) in descending order into VkSubmit and RingQueue:
        for (u32 v = 100u; v >= 1u; --v) {
            RecordUs(Metric::VkSubmit, v);
            RecordNs(Metric::RingQueue, static_cast<u64>(v) * 1000ull);
        }

        // Feed 5000 samples (> kRingSampleCapacity = 2048) into WsiPresent to test ring wrap:
        // last 2048 samples are all 300 us except the very last one (900 us).
        for (u32 i = 0u; i < 5000u - 1u; ++i) {
            RecordUs(Metric::WsiPresent, i < (5000u - kRingSampleCapacity) ? 9999u : 300u);
        }
        RecordUs(Metric::WsiPresent, 900u);

        // Inter-submit gap: return at 1_000_000 ns -> next enqueue at 1_250_000 ns => 250 us:
        NoteSubmitReturnedNs(1'000'000ull);
        NoteNextEnqueueOrSubmitNs(1'250'000ull);

        const Snapshot snap = TakeWindowSnapshotAndReset();
        assert(snap[Metric::VkSubmit].sample_count == 100u);
        assert(snap[Metric::VkSubmit].p50_us == 50u);
        assert(snap[Metric::VkSubmit].p95_us == 95u);
        assert(snap[Metric::VkSubmit].p99_us == 99u);
        assert(snap[Metric::VkSubmit].max_us == 100u);

        assert(snap[Metric::RingQueue].sample_count == 100u);
        assert(snap[Metric::RingQueue].p50_us == 50u);
        assert(snap[Metric::RingQueue].p95_us == 95u);
        assert(snap[Metric::RingQueue].p99_us == 99u);
        assert(snap[Metric::RingQueue].max_us == 100u);

        assert(snap[Metric::WsiPresent].sample_count == kRingSampleCapacity);
        assert(snap[Metric::WsiPresent].p50_us == 300u);
        assert(snap[Metric::WsiPresent].p95_us == 300u);
        assert(snap[Metric::WsiPresent].max_us == 900u);

        assert(snap[Metric::InterSubmitGap].sample_count == 1u);
        assert(snap[Metric::InterSubmitGap].p50_us == 250u);
        assert(snap[Metric::InterSubmitGap].max_us == 250u);

        char line[512];
        const std::size_t len = FormatSummaryLine(snap, line, sizeof(line));
        assert(len > 0u);
        const std::string_view sv{line, len};
        assert(sv.starts_with("Submit latency (us p50/p95/max): "));
        assert(sv.find("vk_submit 50/95/100 (p99 99)") != std::string_view::npos);
        assert(sv.find("ring_q 50/95/100 (p99 99)") != std::string_view::npos);
        assert(sv.find("inter_submit_gap 250/250/250") != std::string_view::npos);
        assert(sv.find("present 300/300/900") != std::string_view::npos);

        // Subsequent snapshot on an idle window must be empty:
        const Snapshot after = TakeWindowSnapshotAndReset();
        assert(!after.HasAnySamples());

        assert(no_alloc.Count() == 0u);
    }

    Vulkan::SetSubmitLatencyTraceForTest(-1);
    ResetForTest();
}

} // namespace

int main() {
    TestOptInDefaultsAndEnvToggles();
    TestIncrementalSlicePublishAndPresenterUnblock();
    TestAdaptiveLowLatencyBurstWhenGpuIdle();
    TestDeviceLostDrainShutdownAndCopyStageHelpers();
    TestSpanDedupBounded5000ChunksStressAndRfoSkip();
    TestSpanDedupMruFourChunks2000DrawsAndRepeatedDrawSkip();
    TestSubmitLatencyTraceZeroAllocAndPercentiles();

    std::printf("PASS: wave9c-submit-latency-and-dedup-test\n");
    return 0;
}
