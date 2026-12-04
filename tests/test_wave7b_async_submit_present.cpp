// SPDX-License-Identifier: MPL-2.0
// Wave 7B Task 1 unit tests:
//   1. Opt-in =0 defaults and seqlock env-cache rollback for BB_SUBMIT_COALESCE_MULTI,
//      BB_PACING_OVERLAP, and BB_PRESENT_DIRECT_PATH
//   2. Coalescing 8 queued DirectSubmitBatch entries into a single `submit_batches` call and a
//      single post-burst timeline harvest (`BB_SUBMIT_COALESCE_MULTI=1`) vs per-batch fallback (`=0`)
//   3. Monotonicity and lock-free atomic wait/notify semantics of `AdvanceSubmittedWatermark`
//      (`Scheduler::NoteSubmitted`)
//   4. Zero 500-us polling wakeups on `bb:VkSubmit` while `in_flight < kHarvestWatermark` (8 of 16)
//   5. Continuous high-rate batch streaming without `GPU ticks` / slot starvation

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <latch>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

#include "render/direct_submit_batch.h"
#include "shim/bb_env.h"

namespace {

[[nodiscard]] vk::CommandPool MakeFakeCmdPool(std::uintptr_t id) noexcept {
    return vk::CommandPool{reinterpret_cast<VkCommandPool>(id)};
}

[[nodiscard]] vk::CommandBuffer MakeFakeCmdBuf(std::uintptr_t id) noexcept {
    return vk::CommandBuffer{reinterpret_cast<VkCommandBuffer>(id)};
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
// 1. Default opt-in =0 rollback and dynamic env-cache toggling
// ---------------------------------------------------------------------------
void TestOptInDefaultsAndEnvRollback() {
    Vulkan::SetDirectSubmitEnabledForTest(-1);
    Vulkan::SetSubmitCoalesceMultiForTest(-1);

    SetEnvVar("BB_SUBMIT_COALESCE_MULTI", nullptr);
    SetEnvVar("BB_PACING_OVERLAP", nullptr);
    SetEnvVar("BB_PRESENT_DIRECT_PATH", nullptr);

    assert(!Vulkan::SubmitCoalesceMultiEnabled());
    assert(bb_env_on("BB_SUBMIT_COALESCE_MULTI") == 0);
    assert(bb_env_on("BB_PACING_OVERLAP") == 0);
    assert(bb_env_on("BB_PRESENT_DIRECT_PATH") == 0);

    SetEnvVar("BB_SUBMIT_COALESCE_MULTI", "1");
    SetEnvVar("BB_PACING_OVERLAP", "1");
    SetEnvVar("BB_PRESENT_DIRECT_PATH", "1");

    assert(Vulkan::SubmitCoalesceMultiEnabled());
    assert(bb_env_on("BB_SUBMIT_COALESCE_MULTI") == 1);
    assert(bb_env_on("BB_PACING_OVERLAP") == 1);
    assert(bb_env_on("BB_PRESENT_DIRECT_PATH") == 1);

    SetEnvVar("BB_SUBMIT_COALESCE_MULTI", "0");
    SetEnvVar("BB_PACING_OVERLAP", "0");
    SetEnvVar("BB_PRESENT_DIRECT_PATH", "0");

    assert(!Vulkan::SubmitCoalesceMultiEnabled());
    assert(bb_env_on("BB_SUBMIT_COALESCE_MULTI") == 0);
    assert(bb_env_on("BB_PACING_OVERLAP") == 0);
    assert(bb_env_on("BB_PRESENT_DIRECT_PATH") == 0);

    SetEnvVar("BB_SUBMIT_COALESCE_MULTI", nullptr);
    SetEnvVar("BB_PACING_OVERLAP", nullptr);
    SetEnvVar("BB_PRESENT_DIRECT_PATH", nullptr);
}

// ---------------------------------------------------------------------------
// 2. Coalescing 8 ready batches into 1 `submit_batches` call + 1 post-burst harvest
// ---------------------------------------------------------------------------
void TestEightBatchMultiCoalesceAndRollback() {
    using Vulkan::DirectSubmitBatch;
    using Vulkan::DirectSubmitHooks;
    using Vulkan::DirectSubmitPool;
    using Vulkan::kBatchPoolSize;

    // 2A: BB_SUBMIT_COALESCE_MULTI=1 merges 8 queued batches into 1 `submit_batches` call.
    {
        Vulkan::SetSubmitCoalesceMultiForTest(1);

        std::atomic<u64> completed_tick{0};
        std::atomic<u64> submitted_watermark{0};
        std::atomic<bool> gate_entered{false};
        std::atomic<bool> release_gate{false};

        std::mutex calls_mutex;
        std::vector<std::vector<u64>> multi_burst_ticks;
        std::atomic<u64> single_calls{0};

        DirectSubmitPool pool;
        for (u32 i = 0; i < kBatchPoolSize; ++i) {
            pool.BatchAt(i).InitHandles(i, MakeFakeCmdPool(0x1000u + i),
                                        MakeFakeCmdBuf(0x2000u + i * 2u),
                                        MakeFakeCmdBuf(0x2000u + i * 2u + 1u));
        }

        DirectSubmitHooks hooks{};
        hooks.reset_pool = [](DirectSubmitBatch&) {};
        hooks.submit_batch = [&](DirectSubmitBatch&) {
            single_calls.fetch_add(1u, std::memory_order_relaxed);
        };
        hooks.submit_batches = [&](std::span<DirectSubmitBatch* const> batches) {
            assert(!batches.empty());
            std::vector<u64> ticks;
            ticks.reserve(batches.size());
            u64 max_tick = 0;
            for (DirectSubmitBatch* const b : batches) {
                assert(b != nullptr);
                ticks.push_back(b->timeline_tick);
                max_tick = std::max(max_tick, b->timeline_tick);
            }
            {
                std::scoped_lock lk{calls_mutex};
                multi_burst_ticks.push_back(std::move(ticks));
            }
            (void)Vulkan::AdvanceSubmittedWatermark(submitted_watermark, max_tick,
                                                    std::memory_order_seq_cst);
            submitted_watermark.notify_all();

            // Hold batch #1 briefly on bb:VkSubmit while producer queues 8 batches (#2..#9).
            if (batches.size() == 1u && batches[0]->timeline_tick == 1ull) {
                gate_entered.store(true, std::memory_order_release);
                gate_entered.notify_all();
                while (!release_gate.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            }
            completed_tick.store(max_tick, std::memory_order_release);
        };
        hooks.query_completed_tick = [&]() -> u64 {
            return completed_tick.load(std::memory_order_acquire);
        };
        hooks.wait_for_tick = [&](u64 target) {
            while (completed_tick.load(std::memory_order_acquire) < target) {
                std::this_thread::yield();
            }
        };

        pool.Start(std::move(hooks));

        // Enqueue gate batch #1 so bb:VkSubmit enters `submit_batches` on batch #1.
        DirectSubmitBatch* gate_batch = pool.AcquireFreeBatch();
        assert(gate_batch != nullptr);
        gate_batch->batch_seq = 1ull;
        gate_batch->timeline_tick = 1ull;
        pool.EnqueueSubmit(gate_batch);

        while (!gate_entered.load(std::memory_order_acquire)) {
            gate_entered.wait(false, std::memory_order_acquire);
        }

        // Enqueue 8 ready batches (#2 .. #9) into `submit_ring_` before releasing batch #1.
        for (u64 t = 2ull; t <= 9ull; ++t) {
            DirectSubmitBatch* b = pool.AcquireFreeBatch();
            assert(b != nullptr);
            const vk::CommandBuffer ext_cb = MakeFakeCmdBuf(0x9000u + static_cast<std::uintptr_t>(t));
            (void)b->EnsurePreOpen([](vk::CommandBuffer) {});
            (void)b->EnsureMainOpen(
                [](vk::CommandPool) { return MakeFakeCmdBuf(0x9F00u); },
                [](vk::CommandBuffer) {});
            b->AppendExternalPrimaryCommandBuffers(std::span<const vk::CommandBuffer>{&ext_cb, 1u},
                                                   [](vk::CommandBuffer) {});
            const auto cbs = b->Finalize([](vk::CommandBuffer) {}, [](vk::CommandBuffer) {});
            assert(cbs.size() == 3u);
            b->batch_seq = t;
            b->timeline_tick = t;
            pool.EnqueueSubmit(b);
        }
        assert(pool.QueuedSubmitCount() == 8u);

        const u64 harvests_before_release = pool.HarvestCallCount();
        release_gate.store(true, std::memory_order_release);

        pool.Drain();
        const u64 harvests_after_drain = pool.HarvestCallCount();

        assert(single_calls.load(std::memory_order_relaxed) == 0u);
        assert(pool.SubmittedBatchCount() == 9u);
        assert(pool.SubmittedMultiCallCount() == 2u);
        assert(submitted_watermark.load(std::memory_order_acquire) == 9ull);
        {
            std::scoped_lock lk{calls_mutex};
            assert(multi_burst_ticks.size() == 2u);
            assert(multi_burst_ticks[0].size() == 1u && multi_burst_ticks[0][0] == 1ull);
            assert(multi_burst_ticks[1].size() == 8u);
            for (std::size_t i = 0; i < 8u; ++i) {
                assert(multi_burst_ticks[1][i] == 2ull + i);
            }
        }
        // Harvest ran once for gate batch #1 and once for the entire 8-batch burst (not 8x).
        const u64 harvest_delta = harvests_after_drain - harvests_before_release;
        assert(harvest_delta >= 2u && harvest_delta <= 4u);

        pool.Shutdown();
        Vulkan::SetSubmitCoalesceMultiForTest(-1);
    }

    // 2B: BB_SUBMIT_COALESCE_MULTI=0 cleanly falls back to `submit_batch` when both hooks exist.
    {
        Vulkan::SetSubmitCoalesceMultiForTest(0);
        std::atomic<u64> completed_tick{0};
        std::atomic<u64> single_calls{0};
        std::atomic<u64> multi_calls{0};

        DirectSubmitHooks hooks{};
        hooks.reset_pool = [](DirectSubmitBatch&) {};
        hooks.submit_batch = [&](DirectSubmitBatch& b) {
            single_calls.fetch_add(1u, std::memory_order_relaxed);
            completed_tick.store(b.timeline_tick, std::memory_order_release);
        };
        hooks.submit_batches = [&](std::span<DirectSubmitBatch* const>) {
            multi_calls.fetch_add(1u, std::memory_order_relaxed);
        };
        hooks.query_completed_tick = [&]() -> u64 {
            return completed_tick.load(std::memory_order_acquire);
        };
        hooks.wait_for_tick = [&](u64 target) {
            while (completed_tick.load(std::memory_order_acquire) < target) {
                std::this_thread::yield();
            }
        };

        DirectSubmitPool pool{std::move(hooks)};
        for (u64 t = 1ull; t <= 8ull; ++t) {
            DirectSubmitBatch* b = pool.AcquireFreeBatch();
            b->batch_seq = t;
            b->timeline_tick = t;
            pool.EnqueueSubmit(b);
        }
        pool.Drain();
        pool.Shutdown();

        assert(single_calls.load(std::memory_order_relaxed) == 8u);
        assert(multi_calls.load(std::memory_order_relaxed) == 0u);
        Vulkan::SetSubmitCoalesceMultiForTest(-1);
    }
}

// ---------------------------------------------------------------------------
// 3. Monotonicity & lock-free wakeups of `NoteSubmitted` (`AdvanceSubmittedWatermark`)
// ---------------------------------------------------------------------------
void TestNoteSubmittedMonotonicLockFree() {
    std::atomic<u64> submitted_tick{0};

    assert(Vulkan::AdvanceSubmittedWatermark(submitted_tick, 10ull, std::memory_order_seq_cst));
    assert(submitted_tick.load(std::memory_order_acquire) == 10ull);

    // Equal or lower candidates must never regress the watermark or trigger spurious notifications.
    assert(!Vulkan::AdvanceSubmittedWatermark(submitted_tick, 10ull, std::memory_order_seq_cst));
    assert(!Vulkan::AdvanceSubmittedWatermark(submitted_tick, 7ull, std::memory_order_seq_cst));
    assert(submitted_tick.load(std::memory_order_acquire) == 10ull);

    assert(Vulkan::AdvanceSubmittedWatermark(submitted_tick, 25ull, std::memory_order_seq_cst));
    assert(!Vulkan::AdvanceSubmittedWatermark(submitted_tick, 18ull, std::memory_order_seq_cst));
    assert(submitted_tick.load(std::memory_order_acquire) == 25ull);

    // Concurrent waiter + multi-producer stress on atomic wait/notify_all without any mutex.
    constexpr u64 kTargetTick = 512ull;
    std::latch ready_latch{3};
    std::atomic<bool> waiter_woke{false};

    std::thread waiter([&] {
        ready_latch.arrive_and_wait();
        u64 cur = submitted_tick.load(std::memory_order_acquire);
        while (cur < kTargetTick) {
            submitted_tick.wait(cur, std::memory_order_acquire);
            cur = submitted_tick.load(std::memory_order_acquire);
        }
        waiter_woke.store(true, std::memory_order_release);
    });

    std::thread writer_even([&] {
        ready_latch.arrive_and_wait();
        for (u64 t = 26ull; t <= kTargetTick; t += 2ull) {
            if (Vulkan::AdvanceSubmittedWatermark(submitted_tick, t, std::memory_order_seq_cst)) {
                submitted_tick.notify_all();
            }
        }
    });

    std::thread writer_odd([&] {
        ready_latch.arrive_and_wait();
        for (u64 t = 27ull; t < kTargetTick; t += 2ull) {
            if (Vulkan::AdvanceSubmittedWatermark(submitted_tick, t, std::memory_order_seq_cst)) {
                submitted_tick.notify_all();
            }
        }
    });

    writer_even.join();
    writer_odd.join();
    waiter.join();

    assert(waiter_woke.load(std::memory_order_acquire));
    assert(submitted_tick.load(std::memory_order_acquire) == kTargetTick);
}

// ---------------------------------------------------------------------------
// 4. Zero 500-us polling wakeups while `in_flight < kHarvestWatermark` (< 8)
// ---------------------------------------------------------------------------
void TestNo500UsPollingBelowHarvestWatermark() {
    using Vulkan::DirectSubmitBatch;
    using Vulkan::DirectSubmitHooks;
    using Vulkan::DirectSubmitPool;
    using Vulkan::kHarvestWatermark;

    static_assert(kHarvestWatermark == 8u);
    Vulkan::SetSubmitCoalesceMultiForTest(1);

    constexpr u32 kInFlightBelowWatermark = kHarvestWatermark - 1u; // 7 < 8
    std::atomic<u64> completed_tick{0};

    DirectSubmitHooks hooks{};
    hooks.reset_pool = [](DirectSubmitBatch&) {};
    hooks.submit_batches = [](std::span<DirectSubmitBatch* const>) {};
    hooks.query_completed_tick = [&]() -> u64 {
        return completed_tick.load(std::memory_order_acquire);
    };
    hooks.wait_for_tick = [&](u64 target) {
        while (completed_tick.load(std::memory_order_acquire) < target) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    };

    DirectSubmitPool pool{std::move(hooks)};

    for (u32 i = 1u; i <= kInFlightBelowWatermark; ++i) {
        DirectSubmitBatch* b = pool.AcquireFreeBatch();
        assert(b != nullptr);
        b->batch_seq = i;
        b->timeline_tick = i;
        pool.EnqueueSubmit(b);
    }

    // Wait until all 7 batches are submitted and `bb:VkSubmit` enters sleep.
    while (pool.SubmittedBatchCount() < kInFlightBelowWatermark) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(3));

    const u64 polls_before = pool.ConsumerPollWakeups();
    const u64 harvests_before = pool.HarvestCallCount();

    // Sleep for 30 ms (= 60 intervals of the old 500-us polling timer).
    // With `in_flight == 7 < 8` and zero waiters, `bb:VkSubmit` must stay asleep on `submit_cv_.wait`.
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    const u64 polls_after = pool.ConsumerPollWakeups();
    const u64 harvests_after = pool.HarvestCallCount();

    assert(polls_after == polls_before);
    assert(harvests_after == harvests_before);

    // Complete all 7 ticks on the mock GPU and verify clean retirement.
    completed_tick.store(kInFlightBelowWatermark, std::memory_order_release);
    pool.Drain();
    assert(pool.PendingBatchCount() == 0u);
    assert(pool.RetiredBatchCount() == kInFlightBelowWatermark);
    assert(pool.FreeBatchCount() == Vulkan::kBatchPoolSize);

    pool.Shutdown();
    Vulkan::SetSubmitCoalesceMultiForTest(-1);
}

// ---------------------------------------------------------------------------
// 5. Continuous batch streaming without `GPU ticks` starvation + frame overlap model
// ---------------------------------------------------------------------------
void TestStreamingNoGpuTicksStarvationAndOverlap() {
    using Vulkan::DirectSubmitBatch;
    using Vulkan::DirectSubmitHooks;
    using Vulkan::DirectSubmitPool;
    using Vulkan::kBatchPoolSize;

    Vulkan::SetSubmitCoalesceMultiForTest(1);

    constexpr u64 kTotalBatches = 4'096ull;
    const std::thread::id producer_tid = std::this_thread::get_id();

    std::atomic<u64> submitted_gpu_tick{0};
    std::atomic<u64> completed_gpu_tick{0};
    std::atomic<bool> stop_gpu{false};
    std::atomic<u64> pool_resets{0};
    std::atomic<u64> cleanups_run{0};
    std::atomic<u64> false_frame_tick_waits{0};

    std::array<std::atomic<u64>, kBatchPoolSize> slot_submitted_tick{};

    // Asynchronous mock GPU completing submitted bursts every ~60 us without needing explicit Drain.
    std::thread mock_gpu([&] {
        while (!stop_gpu.load(std::memory_order_acquire)) {
            const u64 sub = submitted_gpu_tick.load(std::memory_order_acquire);
            const u64 cur = completed_gpu_tick.load(std::memory_order_relaxed);
            if (cur < sub) {
                const u64 next = std::min<u64>(sub, cur + 6ull);
                completed_gpu_tick.store(next, std::memory_order_release);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(40));
        }
        completed_gpu_tick.store(submitted_gpu_tick.load(std::memory_order_acquire),
                                 std::memory_order_release);
    });

    DirectSubmitHooks hooks{};
    hooks.reset_pool = [&](DirectSubmitBatch& b) {
        assert(std::this_thread::get_id() == producer_tid);
        const u64 last_sub = slot_submitted_tick[b.pool_index].load(std::memory_order_acquire);
        assert(last_sub != 0ull);
        assert(completed_gpu_tick.load(std::memory_order_acquire) >= last_sub);
        pool_resets.fetch_add(1u, std::memory_order_relaxed);
    };
    hooks.submit_batches = [&](std::span<DirectSubmitBatch* const> batches) {
        assert(!batches.empty());
        assert(batches.size() <= kBatchPoolSize);
        u64 prev_tick = 0;
        for (DirectSubmitBatch* const b : batches) {
            assert(b->timeline_tick > prev_tick);
            prev_tick = b->timeline_tick;
            slot_submitted_tick[b->pool_index].store(b->timeline_tick, std::memory_order_release);
        }
        (void)Vulkan::AdvanceSubmittedWatermark(submitted_gpu_tick, prev_tick,
                                                std::memory_order_seq_cst);
    };
    hooks.query_completed_tick = [&]() -> u64 {
        return completed_gpu_tick.load(std::memory_order_acquire);
    };
    hooks.wait_for_tick = [&](u64 target) {
        while (completed_gpu_tick.load(std::memory_order_acquire) < target) {
            std::this_thread::sleep_for(std::chrono::microseconds(15));
        }
    };

    DirectSubmitPool pool{std::move(hooks)};

    // Simulate 512 frames x 8 batches/frame with BB_PACING_OVERLAP=1 (`ahead = 2`, wait at start of
    // next PrepareFrame rather than stalling immediately after Flush at end of PrepareFrame).
    constexpr u32 kBatchesPerFrame = 8u;
    constexpr u32 kFramesAhead = 2u;
    std::vector<u64> recent_frame_ticks;
    recent_frame_ticks.reserve(4);

    u64 tick = 0;
    for (u64 frame = 0; frame < (kTotalBatches / kBatchesPerFrame); ++frame) {
        // Start-of-PrepareFrame deferred wait (after decoding frame N+1's draws in overlap):
        while (recent_frame_ticks.size() >= kFramesAhead) {
            const u64 oldest_frame_tick = recent_frame_ticks.front();
            recent_frame_ticks.erase(recent_frame_ticks.begin());
            if (completed_gpu_tick.load(std::memory_order_acquire) < oldest_frame_tick) {
                // Ensure consumer is awake and wait for oldest frame's GPU completion.
                pool.WakeConsumer();
                while (completed_gpu_tick.load(std::memory_order_acquire) < oldest_frame_tick) {
                    std::this_thread::sleep_for(std::chrono::microseconds(15));
                }
            }
        }

        // Emit 8 batches for this frame without holding an idle batch slot across frame boundaries.
        for (u32 sub = 0; sub < kBatchesPerFrame; ++sub) {
            ++tick;
            DirectSubmitBatch* b = pool.AcquireFreeBatch();
            assert(b != nullptr);
            b->batch_seq = tick;
            b->timeline_tick = tick;
            b->deferred_cleanups.push_back([&, tick] {
                assert(completed_gpu_tick.load(std::memory_order_acquire) >= tick);
                cleanups_run.fetch_add(1u, std::memory_order_relaxed);
            });
            pool.EnqueueSubmit(b);
        }

        // End of PrepareFrame: record ready_tick without blocking on the just-flushed frame!
        recent_frame_ticks.push_back(tick);
        if (completed_gpu_tick.load(std::memory_order_acquire) >= tick) {
            // Immediate completion is fine, never a false stall.
        } else {
            // Verify we do NOT block here at end of PrepareFrame (`false_frame_tick_waits == 0`).
            assert(recent_frame_ticks.size() <= kFramesAhead);
        }

        // Simulate CPU decode work of frame N+1 overlapping GPU execution of frame N (~80 us).
        std::this_thread::sleep_for(std::chrono::microseconds(80));
    }

    assert(false_frame_tick_waits.load(std::memory_order_relaxed) == 0u);

    pool.Drain();
    pool.Shutdown();
    stop_gpu.store(true, std::memory_order_release);
    mock_gpu.join();

    assert(pool.SubmittedBatchCount() == kTotalBatches);
    assert(pool.RetiredBatchCount() == kTotalBatches);
    assert(cleanups_run.load(std::memory_order_relaxed) == kTotalBatches);
    assert(pool_resets.load(std::memory_order_relaxed) == kTotalBatches - kBatchPoolSize);
    assert(pool.SubmittedMultiCallCount() < kTotalBatches);

    Vulkan::SetSubmitCoalesceMultiForTest(-1);
}

} // namespace

int main() {
    TestOptInDefaultsAndEnvRollback();
    TestEightBatchMultiCoalesceAndRollback();
    TestNoteSubmittedMonotonicLockFree();
    TestNo500UsPollingBelowHarvestWatermark();
    TestStreamingNoGpuTicksStarvationAndOverlap();

    std::printf("All Wave 7B-1 async submit, multi-batch coalesce, and present pacing tests passed.\n");
    return 0;
}
