// SPDX-License-Identifier: MPL-2.0
// DirectSubmitPool & BB_VK_DIRECT_SUBMIT implementation for the translation layer runtime.

#include "render/direct_submit_batch.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#include "shim/bb_env.h"

namespace Vulkan {

namespace {

std::atomic<int> g_direct_submit_override{-1};

void AdvanceMonotonicMax(std::atomic<u64>& target, u64 candidate) noexcept {
    u64 cur = target.load(std::memory_order_relaxed);
    while (cur < candidate &&
           !target.compare_exchange_weak(cur, candidate, std::memory_order_release,
                                         std::memory_order_relaxed)) {
    }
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
    submit_thread_ = std::thread(&DirectSubmitPool::WorkerLoop, this);
}

DirectSubmitBatch* DirectSubmitPool::AcquireFreeBatch() {
    DirectSubmitBatch* batch = nullptr;
    if (!free_ring_.TryPop(batch)) [[unlikely]] {
        std::unique_lock lk{wake_mutex_};
        producer_waiting_free_.fetch_add(1u, std::memory_order_seq_cst);
        if (consumer_sleeping_.load(std::memory_order_seq_cst)) {
            consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
            submit_cv_.notify_one();
        }
        while (!free_ring_.TryPop(batch, std::memory_order_seq_cst)) {
            if (consumer_sleeping_.load(std::memory_order_seq_cst)) {
                submit_cv_.notify_one();
            }
            free_cv_.wait_for(lk, std::chrono::milliseconds(1));
        }
        producer_waiting_free_.fetch_sub(1u, std::memory_order_seq_cst);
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
    if (!submit_ring_.TryPush(batch, std::memory_order_seq_cst)) [[unlikely]] {
        // Impossible with kBatchPoolSize (16) < kDirectSubmitRingSize (32), guarded defensively.
        std::abort();
    }
    if (consumer_sleeping_.load(std::memory_order_seq_cst)) {
        std::scoped_lock lk{wake_mutex_};
        consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
        submit_cv_.notify_one();
    }
}

void DirectSubmitPool::WakeConsumer() noexcept {
    if (consumer_sleeping_.load(std::memory_order_seq_cst)) {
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
    drain_waiters_.fetch_add(1u, std::memory_order_seq_cst);
    if (consumer_sleeping_.load(std::memory_order_seq_cst)) {
        consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
        submit_cv_.notify_one();
    }
    while (pending_batches_.load(std::memory_order_seq_cst) != 0u) {
        if (consumer_sleeping_.load(std::memory_order_seq_cst)) {
            submit_cv_.notify_one();
        }
        free_cv_.wait_for(lk, std::chrono::milliseconds(1));
    }
    drain_waiters_.fetch_sub(1u, std::memory_order_seq_cst);
}

void DirectSubmitPool::Shutdown() {
    if (!started_.load(std::memory_order_acquire)) {
        return;
    }
    Drain();
    {
        std::scoped_lock lk{wake_mutex_};
        if (stop_requested_.exchange(true, std::memory_order_seq_cst)) {
            // Already stopping or stopped.
        }
        submit_cv_.notify_all();
    }
    if (submit_thread_.joinable()) {
        submit_thread_.join();
    }
    started_.store(false, std::memory_order_release);
}

void DirectSubmitPool::RetireFrontBatch(DirectSubmitBatch* batch) {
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

    if (!free_ring_.TryPush(batch, std::memory_order_seq_cst)) [[unlikely]] {
        std::abort();
    }
    pending_batches_.fetch_sub(1u, std::memory_order_seq_cst);

    if (producer_waiting_free_.load(std::memory_order_seq_cst) != 0u ||
        drain_waiters_.load(std::memory_order_seq_cst) != 0u) {
        std::scoped_lock lk{wake_mutex_};
        free_cv_.notify_all();
    }
}

void DirectSubmitPool::HarvestCompletedNonBlocking() {
    if (in_flight_count_ == 0u) {
        return;
    }
    const u64 completed = hooks_.query_completed_tick ? hooks_.query_completed_tick() : 0ull;
    while (in_flight_count_ != 0u) {
        DirectSubmitBatch* const front = in_flight_[in_flight_head_ & (kBatchPoolSize - 1u)];
        if (front->timeline_tick > completed) {
            break;
        }
        RetireFrontBatch(front);
    }
}

void DirectSubmitPool::WaitAndRetireOldest() {
    HarvestCompletedNonBlocking();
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
    while (in_flight_count_ != 0u) {
        DirectSubmitBatch* const front = in_flight_[in_flight_head_ & (kBatchPoolSize - 1u)];
        if (front->timeline_tick > completed) {
            break;
        }
        RetireFrontBatch(front);
    }
}

void DirectSubmitPool::WorkerLoop() {
    worker_tid_.store(std::this_thread::get_id(), std::memory_order_release);
    if (hooks_.on_worker_start) {
        hooks_.on_worker_start();
    }

    while (true) {
        // 1. Drain ready batches from `submit_ring_` first so `vkQueueSubmit2` never waits behind
        //    an older in-flight `vkWaitSemaphores` unless all 16 slots are full.
        bool did_work = false;
        while (in_flight_count_ < kBatchPoolSize) {
            DirectSubmitBatch* batch = nullptr;
            if (!submit_ring_.TryPop(batch)) {
                break;
            }
            did_work = true;
            if (hooks_.submit_batch) {
                hooks_.submit_batch(*batch);
            }
            submitted_batches_.fetch_add(1u, std::memory_order_relaxed);
            in_flight_[in_flight_tail_ & (kBatchPoolSize - 1u)] = batch;
            ++in_flight_tail_;
            ++in_flight_count_;
            HarvestCompletedNonBlocking();
        }

        // 2. Non-blocking completion check on remaining in-flight batches.
        if (!did_work && in_flight_count_ != 0u) {
            const u32 before = in_flight_count_;
            HarvestCompletedNonBlocking();
            did_work = (in_flight_count_ != before);
        }

        // 3. Block on oldest GPU timeline tick ONLY when slots must be freed immediately:
        //    pool full, producer waiting for a free slot, explicit Drain(), or Shutdown().
        const bool must_retire_now =
            in_flight_count_ != 0u &&
            (in_flight_count_ >= kBatchPoolSize ||
             producer_waiting_free_.load(std::memory_order_seq_cst) != 0u ||
             drain_waiters_.load(std::memory_order_seq_cst) != 0u ||
             stop_requested_.load(std::memory_order_acquire));
        if (must_retire_now) {
            WaitAndRetireOldest();
            continue;
        }

        if (!submit_ring_.Empty()) {
            continue;
        }

        if (stop_requested_.load(std::memory_order_acquire) && in_flight_count_ == 0u &&
            submit_ring_.Empty()) {
            return;
        }

        // 4. Sleep on `submit_cv_` using Dekker ordering with `consumer_sleeping_` so an active
        //    consumer pays zero mutex/futex overhead on the producer side.
        std::unique_lock lk{wake_mutex_};
        consumer_sleeping_.store(true, std::memory_order_seq_cst);

        const bool need_immediate_wake =
            !submit_ring_.Empty(std::memory_order_seq_cst) ||
            (in_flight_count_ != 0u &&
             (producer_waiting_free_.load(std::memory_order_seq_cst) != 0u ||
              drain_waiters_.load(std::memory_order_seq_cst) != 0u)) ||
            (stop_requested_.load(std::memory_order_acquire) && in_flight_count_ == 0u);

        if (!need_immediate_wake) {
            if (in_flight_count_ == 0u) {
                submit_cv_.wait(lk);
            } else {
                submit_cv_.wait_for(lk, std::chrono::microseconds(500));
            }
        }
        consumer_sleeping_.store(false, std::memory_order_seq_cst);
    }
}

} // namespace Vulkan
