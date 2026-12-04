// SPDX-License-Identifier: MPL-2.0
// DirectSubmitPool & BB_VK_DIRECT_SUBMIT / BB_SUBMIT_COALESCE_MULTI implementation for the
// translation layer runtime.

#include "render/direct_submit_batch.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#include "shim/bb_env.h"

namespace Vulkan {

namespace {

std::atomic<int> g_direct_submit_override{-1};
std::atomic<int> g_submit_coalesce_multi_override{-1};

void AdvanceMonotonicMax(std::atomic<u64>& target, u64 candidate) noexcept {
    (void)AdvanceSubmittedWatermark(target, candidate, std::memory_order_release);
}

} // namespace

bool DirectSubmitEnabled() noexcept {
    const int ov = g_direct_submit_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_VK_DIRECT_SUBMIT") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetDirectSubmitEnabledForTest(int mode) noexcept {
    g_direct_submit_override.store(mode, std::memory_order_relaxed);
}

bool SubmitCoalesceMultiEnabled() noexcept {
    const int ov = g_submit_coalesce_multi_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_SUBMIT_COALESCE_MULTI") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetSubmitCoalesceMultiForTest(int mode) noexcept {
    g_submit_coalesce_multi_override.store(mode, std::memory_order_relaxed);
}

DirectSubmitPool::DirectSubmitPool() noexcept {
    for (u32 i = 0; i < kBatchPoolSize; ++i) {
        batches_[i].pool_index = i;
        const bool ok = free_ring_.TryPush(&batches_[i]);
        if (!ok) {
            std::abort();
        }
    }
}

DirectSubmitPool::DirectSubmitPool(DirectSubmitHooks hooks) : DirectSubmitPool() {
    Start(std::move(hooks));
}

DirectSubmitPool::~DirectSubmitPool() {
    Shutdown();
}

void DirectSubmitPool::Start(DirectSubmitHooks hooks) {
    bool expected = false;
    if (!started_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }
    hooks_ = std::move(hooks);
    stop_requested_.store(false, std::memory_order_release);
    wake_state_.store(0u, std::memory_order_release);
    retire_state_.store(0u, std::memory_order_release);
    submit_thread_ = std::thread(&DirectSubmitPool::WorkerLoop, this);
}

DirectSubmitBatch* DirectSubmitPool::AcquireFreeBatch() {
    DirectSubmitBatch* batch = nullptr;
    if (!free_ring_.TryPop(batch, std::memory_order_acquire)) [[unlikely]] {
        std::unique_lock lk{wake_mutex_};
        producer_waiting_free_.fetch_add(1u, std::memory_order_acq_rel);
        for (;;) {
            (void)retire_state_.fetch_or(kRetireHasWaiters, std::memory_order_acq_rel);
            if (free_ring_.TryPop(batch, std::memory_order_acquire)) {
                break;
            }
            const u32 prev_wake = wake_state_.fetch_or(kWakeWorkPending, std::memory_order_acq_rel);
            if ((prev_wake & kWakeConsumerSleeping) != 0u) {
                consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
                submit_cv_.notify_one();
            }
            free_cv_.wait(lk);
        }
        const u32 rem_free = producer_waiting_free_.fetch_sub(1u, std::memory_order_acq_rel) - 1u;
        if (rem_free == 0u && drain_waiters_.load(std::memory_order_acquire) == 0u) {
            retire_state_.fetch_and(~kRetireHasWaiters, std::memory_order_acq_rel);
        }
    }

    if (batch->needs_pool_reset) {
        if (hooks_.reset_pool) {
            hooks_.reset_pool(*batch);
        }
        batch->PrepareAfterPoolReset();
    }
    return batch;
}

void DirectSubmitPool::EnqueueSubmit(DirectSubmitBatch* batch) {
    if (batch == nullptr) {
        return;
    }
    batch->needs_pool_reset = true;
    pending_batches_.fetch_add(1u, std::memory_order_acq_rel);
    if (!submit_ring_.TryPush(batch, std::memory_order_release)) [[unlikely]] {
        // Impossible with kBatchPoolSize (16) < kDirectSubmitRingSize (32), guarded defensively.
        std::abort();
    }
    const u32 prev_wake = wake_state_.fetch_or(kWakeWorkPending, std::memory_order_acq_rel);
    if ((prev_wake & kWakeConsumerSleeping) != 0u) {
        std::scoped_lock lk{wake_mutex_};
        consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
        submit_cv_.notify_one();
    }
}

void DirectSubmitPool::WakeConsumer() noexcept {
    const u32 prev_wake = wake_state_.fetch_or(kWakeWorkPending, std::memory_order_acq_rel);
    if ((prev_wake & kWakeConsumerSleeping) != 0u) {
        std::scoped_lock lk{wake_mutex_};
        consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
        submit_cv_.notify_one();
    }
}

void DirectSubmitPool::Drain() {
    if (!started_.load(std::memory_order_acquire)) {
        return;
    }
    if (pending_batches_.load(std::memory_order_acquire) == 0u) {
        return;
    }
    std::unique_lock lk{wake_mutex_};
    drain_waiters_.fetch_add(1u, std::memory_order_acq_rel);
    for (;;) {
        (void)retire_state_.fetch_or(kRetireHasWaiters, std::memory_order_acq_rel);
        if (pending_batches_.load(std::memory_order_acquire) == 0u) {
            break;
        }
        const u32 prev_wake = wake_state_.fetch_or(kWakeWorkPending, std::memory_order_acq_rel);
        if ((prev_wake & kWakeConsumerSleeping) != 0u) {
            consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
            submit_cv_.notify_one();
        }
        free_cv_.wait(lk);
    }
    const u32 rem_drain = drain_waiters_.fetch_sub(1u, std::memory_order_acq_rel) - 1u;
    if (rem_drain == 0u && producer_waiting_free_.load(std::memory_order_acquire) == 0u) {
        retire_state_.fetch_and(~kRetireHasWaiters, std::memory_order_acq_rel);
    }
}

void DirectSubmitPool::Shutdown() {
    if (!started_.load(std::memory_order_acquire)) {
        return;
    }
    Drain();
    {
        std::scoped_lock lk{wake_mutex_};
        (void)stop_requested_.exchange(true, std::memory_order_acq_rel);
        (void)wake_state_.fetch_or(kWakeWorkPending, std::memory_order_acq_rel);
        submit_cv_.notify_all();
    }
    if (submit_thread_.joinable()) {
        submit_thread_.join();
    }
    started_.store(false, std::memory_order_release);
}

void DirectSubmitPool::RetireFrontBatchNoNotify(DirectSubmitBatch* batch) {
    ++in_flight_head_;
    --in_flight_count_;

    for (auto& cleanup : batch->deferred_cleanups) {
        if (cleanup) {
            cleanup();
        }
    }
    batch->deferred_cleanups.clear();

    AdvanceMonotonicMax(last_retired_tick_, batch->timeline_tick);
    retired_batches_.fetch_add(1u, std::memory_order_relaxed);

    if (!free_ring_.TryPush(batch, std::memory_order_release)) [[unlikely]] {
        std::abort();
    }
    pending_batches_.fetch_sub(1u, std::memory_order_acq_rel);
}

void DirectSubmitPool::NotifyFreeWaitersIfNeeded() {
    const u32 prev = retire_state_.fetch_or(kRetireBatchFreed, std::memory_order_acq_rel);
    if ((prev & kRetireHasWaiters) != 0u ||
        producer_waiting_free_.load(std::memory_order_acquire) != 0u ||
        drain_waiters_.load(std::memory_order_acquire) != 0u) {
        std::scoped_lock lk{wake_mutex_};
        free_cv_.notify_all();
    }
}

u32 DirectSubmitPool::HarvestCompletedNonBlocking() {
    if (in_flight_count_ == 0u) {
        return 0u;
    }
    harvest_calls_.fetch_add(1u, std::memory_order_relaxed);
    const u64 completed = hooks_.query_completed_tick ? hooks_.query_completed_tick() : 0ull;
    u32 retired = 0u;
    while (in_flight_count_ != 0u) {
        DirectSubmitBatch* const front = in_flight_[in_flight_head_ & (kBatchPoolSize - 1u)];
        if (front->timeline_tick > completed) {
            break;
        }
        RetireFrontBatchNoNotify(front);
        ++retired;
    }
    if (retired != 0u) {
        NotifyFreeWaitersIfNeeded();
    }
    return retired;
}

void DirectSubmitPool::WaitAndRetireOldest() {
    if (HarvestCompletedNonBlocking() != 0u && in_flight_count_ < kBatchPoolSize &&
        producer_waiting_free_.load(std::memory_order_acquire) == 0u &&
        drain_waiters_.load(std::memory_order_acquire) == 0u &&
        !stop_requested_.load(std::memory_order_acquire)) {
        return;
    }
    if (in_flight_count_ == 0u) {
        return;
    }
    DirectSubmitBatch* const oldest = in_flight_[in_flight_head_ & (kBatchPoolSize - 1u)];
    const u64 target_tick = oldest->timeline_tick;
    if (hooks_.wait_for_tick && target_tick != 0ull) {
        hooks_.wait_for_tick(target_tick);
    }
    const u64 queried = hooks_.query_completed_tick ? hooks_.query_completed_tick() : 0ull;
    const u64 completed = std::max(target_tick, queried);
    u32 retired = 0u;
    while (in_flight_count_ != 0u) {
        DirectSubmitBatch* const front = in_flight_[in_flight_head_ & (kBatchPoolSize - 1u)];
        if (front->timeline_tick > completed) {
            break;
        }
        RetireFrontBatchNoNotify(front);
        ++retired;
    }
    if (retired != 0u) {
        NotifyFreeWaitersIfNeeded();
    }
}

void DirectSubmitPool::WorkerLoop() {
    worker_tid_.store(std::this_thread::get_id(), std::memory_order_release);
    if (hooks_.on_worker_start) {
        hooks_.on_worker_start();
    }

    while (true) {
        wake_state_.fetch_and(~kWakeWorkPending, std::memory_order_acq_rel);

        const bool coalesce_multi =
            static_cast<bool>(hooks_.submit_batches) &&
            (SubmitCoalesceMultiEnabled() || !static_cast<bool>(hooks_.submit_batch));

        // 1. Drain ready batches from `submit_ring_` first so `vkQueueSubmit2` never waits behind
        //    an older in-flight `vkWaitSemaphores` unless all 16 slots are genuinely busy on GPU.
        bool did_work = false;
        if (coalesce_multi) {
            if (in_flight_count_ >= kBatchPoolSize && !submit_ring_.Empty(std::memory_order_acquire)) {
                (void)HarvestCompletedNonBlocking();
            }
            std::array<DirectSubmitBatch*, kBatchPoolSize> burst{};
            u32 burst_count = 0u;
            bool harvested_for_room = false;
            while (burst_count < kBatchPoolSize) {
                if (in_flight_count_ + burst_count >= kBatchPoolSize) {
                    if (!harvested_for_room && in_flight_count_ != 0u &&
                        !submit_ring_.Empty(std::memory_order_acquire)) {
                        harvested_for_room = true;
                        (void)HarvestCompletedNonBlocking();
                    }
                    if (in_flight_count_ + burst_count >= kBatchPoolSize) {
                        break;
                    }
                }
                DirectSubmitBatch* batch = nullptr;
                if (!submit_ring_.TryPop(batch, std::memory_order_acquire)) {
                    break;
                }
                burst[burst_count++] = batch;
            }
            if (burst_count != 0u) {
                did_work = true;
                hooks_.submit_batches(std::span<DirectSubmitBatch* const>{burst.data(), burst_count});
                submitted_multi_calls_.fetch_add(1u, std::memory_order_relaxed);
                submitted_batches_.fetch_add(burst_count, std::memory_order_relaxed);
                for (u32 i = 0u; i < burst_count; ++i) {
                    in_flight_[in_flight_tail_ & (kBatchPoolSize - 1u)] = burst[i];
                    ++in_flight_tail_;
                    ++in_flight_count_;
                }
                // Harvest completed timeline ticks once per coalesced burst (never per batch).
                (void)HarvestCompletedNonBlocking();
            }
        } else {
            while (in_flight_count_ < kBatchPoolSize) {
                DirectSubmitBatch* batch = nullptr;
                if (!submit_ring_.TryPop(batch, std::memory_order_acquire)) {
                    break;
                }
                did_work = true;
                if (hooks_.submit_batch) {
                    hooks_.submit_batch(*batch);
                } else if (hooks_.submit_batches) {
                    hooks_.submit_batches(std::span<DirectSubmitBatch* const>{&batch, 1u});
                }
                submitted_batches_.fetch_add(1u, std::memory_order_relaxed);
                in_flight_[in_flight_tail_ & (kBatchPoolSize - 1u)] = batch;
                ++in_flight_tail_;
                ++in_flight_count_;
                (void)HarvestCompletedNonBlocking();
            }
        }

        // 2. Non-blocking completion check on remaining in-flight batches.
        if (!did_work && in_flight_count_ != 0u) {
            did_work = (HarvestCompletedNonBlocking() != 0u);
        }

        // 3. Block on oldest GPU timeline tick ONLY when slots must be freed immediately:
        //    pool full, producer waiting for a free slot, explicit Drain(), or Shutdown().
        const bool must_retire_now =
            in_flight_count_ != 0u &&
            (in_flight_count_ >= kBatchPoolSize ||
             producer_waiting_free_.load(std::memory_order_acquire) != 0u ||
             drain_waiters_.load(std::memory_order_acquire) != 0u ||
             stop_requested_.load(std::memory_order_acquire));
        if (must_retire_now) {
            WaitAndRetireOldest();
            continue;
        }

        if (!submit_ring_.Empty(std::memory_order_acquire)) {
            continue;
        }

        if (stop_requested_.load(std::memory_order_acquire) && in_flight_count_ == 0u &&
            submit_ring_.Empty(std::memory_order_acquire)) {
            return;
        }

        // 4. Sleep on `submit_cv_` using single-variable `acq_rel` ordering on `wake_state_`
        //    (zero `seq_cst` fences, zero 500-us polling while `in_flight_count_ < kHarvestWatermark`).
        std::unique_lock lk{wake_mutex_};
        const u32 prev_wake = wake_state_.fetch_or(kWakeConsumerSleeping, std::memory_order_acq_rel);

        const bool need_immediate_wake =
            (prev_wake & kWakeWorkPending) != 0u ||
            !submit_ring_.Empty(std::memory_order_acquire) ||
            (in_flight_count_ != 0u &&
             (producer_waiting_free_.load(std::memory_order_acquire) != 0u ||
              drain_waiters_.load(std::memory_order_acquire) != 0u)) ||
            (stop_requested_.load(std::memory_order_acquire) && in_flight_count_ == 0u);

        if (!need_immediate_wake) {
            if (!coalesce_multi && in_flight_count_ != 0u) {
                if (submit_cv_.wait_for(lk, std::chrono::microseconds(500)) ==
                    std::cv_status::timeout) {
                    consumer_poll_wakeups_.fetch_add(1u, std::memory_order_relaxed);
                }
            } else if (in_flight_count_ < kHarvestWatermark) {
                submit_cv_.wait(lk);
            } else {
                // >= kHarvestWatermark (8 of 16) in flight with no active waiters: opportunistically
                // reclaim completed batches after 2 ms so `free_ring_` never starves `bb:GpuComm`,
                // while waking immediately on any new submission or explicit waiter.
                if (submit_cv_.wait_for(lk, std::chrono::milliseconds(2)) ==
                    std::cv_status::timeout) {
                    consumer_poll_wakeups_.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        }
        wake_state_.fetch_and(~kWakeConsumerSleeping, std::memory_order_acq_rel);
    }
}

} // namespace Vulkan
