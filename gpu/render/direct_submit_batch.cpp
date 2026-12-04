// SPDX-License-Identifier: MPL-2.0
// DirectSubmitPool, BB_VK_DIRECT_SUBMIT / BB_SUBMIT_COALESCE_MULTI / BB_SUBMIT_LATENCY_BOUND,
// and BB_SUBMIT_LATENCY_TRACE implementation for the translation layer runtime.

#include "render/direct_submit_batch.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "shim/bb_env.h"

namespace Vulkan {

namespace {

std::atomic<int> g_direct_submit_override{-1};
std::atomic<int> g_submit_coalesce_multi_override{-1};
std::atomic<int> g_submit_latency_bound_override{-1};
std::atomic<int> g_submit_latency_trace_override{-1};

void AdvanceMonotonicMax(std::atomic<u64>& target, u64 candidate) noexcept {
    (void)AdvanceSubmittedWatermark(target, candidate, std::memory_order_release);
}

struct SubmitLatencyRingState {
    static constexpr u32 kMetrics = SubmitLatencyTrace::kMetricCount;
    static constexpr u32 kCap = SubmitLatencyTrace::kRingSampleCapacity;
    static constexpr u32 kMask = kCap - 1u;

    alignas(64) std::array<std::atomic<u32>, kMetrics> write_pos{};
    alignas(64) std::array<std::atomic<u32>, kMetrics> read_pos{};
    std::array<std::array<std::atomic<u32>, kCap>, kMetrics> samples{};

    alignas(64) std::atomic<u64> last_submit_return_ns{0};
    alignas(64) std::atomic<u64> window_start_ns{0};
    std::atomic<u32> window_flips{0};
};

SubmitLatencyRingState g_latency_trace{};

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

bool SubmitLatencyBoundEnabled() noexcept {
    const int ov = g_submit_latency_bound_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_SUBMIT_LATENCY_BOUND") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetSubmitLatencyBoundForTest(int mode) noexcept {
    g_submit_latency_bound_override.store(mode, std::memory_order_relaxed);
}

bool SubmitLatencyTraceEnabled() noexcept {
    const int ov = g_submit_latency_trace_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_SUBMIT_LATENCY_TRACE") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetSubmitLatencyTraceForTest(int mode) noexcept {
    g_submit_latency_trace_override.store(mode, std::memory_order_relaxed);
}

namespace SubmitLatencyTrace {

u64 NowNs() noexcept {
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void RecordUs(Metric metric, u32 duration_us) noexcept {
    const u32 m = static_cast<u32>(metric);
    if (m >= kMetricCount) [[unlikely]] {
        return;
    }
    const u32 pos = g_latency_trace.write_pos[m].fetch_add(1u, std::memory_order_relaxed);
    g_latency_trace.samples[m][pos & SubmitLatencyRingState::kMask].store(
        duration_us, std::memory_order_relaxed);
}

void RecordNs(Metric metric, u64 duration_ns) noexcept {
    const u64 us64 = duration_ns / 1000ull;
    const u32 clamped = static_cast<u32>(std::min<u64>(us64, 0xFFFF'FFFFull));
    RecordUs(metric, clamped);
}

void NoteSubmitReturnedNs(u64 submit_return_ns) noexcept {
    if (submit_return_ns != 0ull) {
        g_latency_trace.last_submit_return_ns.store(submit_return_ns, std::memory_order_release);
    }
}

void NoteNextEnqueueOrSubmitNs(u64 ts_ns) noexcept {
    if (ts_ns == 0ull) {
        return;
    }
    const u64 prev_ret = g_latency_trace.last_submit_return_ns.exchange(0ull, std::memory_order_acq_rel);
    if (prev_ret != 0ull && ts_ns >= prev_ret) {
        RecordNs(Metric::InterSubmitGap, ts_ns - prev_ret);
    }
}

Snapshot TakeWindowSnapshotAndReset() noexcept {
    Snapshot snap{};
    std::array<u32, kRingSampleCapacity> scratch{};

    for (u32 m = 0u; m < kMetricCount; ++m) {
        const u32 end = g_latency_trace.write_pos[m].load(std::memory_order_acquire);
        u32 begin = g_latency_trace.read_pos[m].exchange(end, std::memory_order_acq_rel);
        u32 raw_count = end - begin;
        if (raw_count == 0u) {
            continue;
        }
        if (raw_count > kRingSampleCapacity) {
            begin = end - kRingSampleCapacity;
            raw_count = kRingSampleCapacity;
        }
        for (u32 i = 0u; i < raw_count; ++i) {
            scratch[i] = g_latency_trace.samples[m][(begin + i) & SubmitLatencyRingState::kMask]
                             .load(std::memory_order_relaxed);
        }
        std::sort(scratch.begin(), scratch.begin() + raw_count);
        Percentiles& out = snap.metrics[m];
        out.sample_count = raw_count;
        out.p50_us = scratch[((raw_count - 1u) * 50u) / 100u];
        out.p95_us = scratch[((raw_count - 1u) * 95u) / 100u];
        out.p99_us = scratch[((raw_count - 1u) * 99u) / 100u];
        out.max_us = scratch[raw_count - 1u];
    }
    return snap;
}

std::size_t FormatSummaryLine(const Snapshot& snap, char* out_buf, std::size_t out_cap) noexcept {
    if (out_buf == nullptr || out_cap == 0u) {
        return 0u;
    }
    const Percentiles& rq = snap[Metric::RingQueue];
    const Percentiles& wc = snap[Metric::WaitCopy];
    const Percentiles& sl = snap[Metric::SubmitLock];
    const Percentiles& vs = snap[Metric::VkSubmit];
    const Percentiles& sn = snap[Metric::SubmitToNotify];
    const Percentiles& ig = snap[Metric::InterSubmitGap];
    const Percentiles& wa = snap[Metric::WsiAcquire];
    const Percentiles& ws = snap[Metric::WaitSubmitted];
    const Percentiles& wf = snap[Metric::WaitFramePool];
    const Percentiles& wp = snap[Metric::WsiPresent];

    const int written = std::snprintf(
        out_buf, out_cap,
        "Submit latency (us p50/p95/max): ring_q %u/%u/%u (p99 %u), wait_copy %u/%u/%u, "
        "submit_lock %u/%u/%u, vk_submit %u/%u/%u (p99 %u), submit_to_notify %u/%u/%u, "
        "inter_submit_gap %u/%u/%u; WSI acquire %u/%u/%u, wait_submitted %u/%u/%u, "
        "wait_frame_pool %u/%u/%u, present %u/%u/%u (submits %u, presents %u)\n",
        rq.p50_us, rq.p95_us, rq.max_us, rq.p99_us,
        wc.p50_us, wc.p95_us, wc.max_us,
        sl.p50_us, sl.p95_us, sl.max_us,
        vs.p50_us, vs.p95_us, vs.max_us, vs.p99_us,
        sn.p50_us, sn.p95_us, sn.max_us,
        ig.p50_us, ig.p95_us, ig.max_us,
        wa.p50_us, wa.p95_us, wa.max_us,
        ws.p50_us, ws.p95_us, ws.max_us,
        wf.p50_us, wf.p95_us, wf.max_us,
        wp.p50_us, wp.p95_us, wp.max_us,
        vs.sample_count, wp.sample_count);
    if (written <= 0) {
        out_buf[0] = '\0';
        return 0u;
    }
    return std::min<std::size_t>(static_cast<std::size_t>(written), out_cap - 1u);
}

void OnFlipMaybePrint(std::chrono::steady_clock::time_point now) noexcept {
    if (!SubmitLatencyTraceEnabled()) {
        return;
    }
    const u64 now_ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
    u64 expected_start = 0ull;
    if (g_latency_trace.window_start_ns.compare_exchange_strong(
            expected_start, now_ns, std::memory_order_acq_rel, std::memory_order_acquire)) {
        g_latency_trace.window_flips.store(1u, std::memory_order_relaxed);
        return;
    }
    const u32 flips = g_latency_trace.window_flips.fetch_add(1u, std::memory_order_relaxed) + 1u;
    constexpr u64 kReportWindowNs = 5'000'000'000ull; // 5 s, aligned with Frame stats cadence
    if (now_ns < expected_start || (now_ns - expected_start) < kReportWindowNs) {
        return;
    }
    if (!g_latency_trace.window_start_ns.compare_exchange_strong(
            expected_start, now_ns, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        return;
    }
    (void)flips;
    g_latency_trace.window_flips.store(0u, std::memory_order_relaxed);
    const Snapshot snap = TakeWindowSnapshotAndReset();
    if (!snap.HasAnySamples()) {
        return;
    }
    char line[512];
    if (FormatSummaryLine(snap, line, sizeof(line)) != 0u) {
        std::fputs(line, stdout);
        std::fflush(stdout);
    }
}

void ResetForTest() noexcept {
    for (u32 m = 0u; m < kMetricCount; ++m) {
        g_latency_trace.write_pos[m].store(0u, std::memory_order_relaxed);
        g_latency_trace.read_pos[m].store(0u, std::memory_order_relaxed);
    }
    g_latency_trace.last_submit_return_ns.store(0ull, std::memory_order_relaxed);
    g_latency_trace.window_start_ns.store(0ull, std::memory_order_relaxed);
    g_latency_trace.window_flips.store(0u, std::memory_order_relaxed);
}

} // namespace SubmitLatencyTrace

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
    batch->submit_aborted = false;
    if (SubmitLatencyTraceEnabled()) [[unlikely]] {
        const u64 ts_ns = SubmitLatencyTrace::NowNs();
        batch->enqueue_ts_ns = ts_ns;
        SubmitLatencyTrace::NoteNextEnqueueOrSubmitNs(ts_ns);
    } else {
        batch->enqueue_ts_ns = 0ull;
    }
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

    if (!batch->submit_aborted) {
        AdvanceMonotonicMax(last_retired_tick_, batch->timeline_tick);
    }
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
        if (!front->submit_aborted && front->timeline_tick > completed) {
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
    const u64 target_tick = oldest->submit_aborted ? 0ull : oldest->timeline_tick;
    if (hooks_.wait_for_tick && target_tick != 0ull) {
        hooks_.wait_for_tick(target_tick);
    }
    const u64 queried = hooks_.query_completed_tick ? hooks_.query_completed_tick() : 0ull;
    const u64 completed = std::max(target_tick, queried);
    u32 retired = 0u;
    while (in_flight_count_ != 0u) {
        DirectSubmitBatch* const front = in_flight_[in_flight_head_ & (kBatchPoolSize - 1u)];
        if (!front->submit_aborted && front->timeline_tick > completed) {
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
        const bool latency_bound = SubmitLatencyBoundEnabled();
        const bool trace_latency = SubmitLatencyTraceEnabled();

        // 1. Drain ready batches from `submit_ring_` first so `vkQueueSubmit2` never waits behind
        //    an older in-flight `vkWaitSemaphores` unless all 16 slots are genuinely busy on GPU.
        bool did_work = false;
        if (coalesce_multi) {
            if (in_flight_count_ >= kBatchPoolSize && !submit_ring_.Empty(std::memory_order_acquire)) {
                (void)HarvestCompletedNonBlocking();
            }

            u32 max_burst = kBatchPoolSize;
            if (latency_bound) {
                const bool urgent_waiter =
                    drain_waiters_.load(std::memory_order_acquire) != 0u ||
                    producer_waiting_free_.load(std::memory_order_acquire) != 0u ||
                    (hooks_.has_urgent_waiter && hooks_.has_urgent_waiter());
                if (in_flight_count_ <= 1u || urgent_waiter) {
                    max_burst = kLatencyBoundLowBurst;
                }
            }

            std::array<DirectSubmitBatch*, kBatchPoolSize> burst{};
            u32 burst_count = 0u;
            bool harvested_for_room = false;
            while (burst_count < max_burst) {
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
                if (trace_latency && batch->enqueue_ts_ns != 0ull) [[unlikely]] {
                    const u64 pop_ns = SubmitLatencyTrace::NowNs();
                    if (pop_ns >= batch->enqueue_ts_ns) {
                        SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::RingQueue,
                                                     pop_ns - batch->enqueue_ts_ns);
                    }
                }
                burst[burst_count++] = batch;
                if (latency_bound && (batch->is_frame_end || batch->urgent_flush)) {
                    break;
                }
            }
            if (burst_count != 0u) {
                did_work = true;
                hooks_.submit_batches(std::span<DirectSubmitBatch* const>{burst.data(), burst_count});
                submitted_multi_calls_.fetch_add(1u, std::memory_order_relaxed);
                u32 actually_submitted = 0u;
                for (u32 i = 0u; i < burst_count; ++i) {
                    if (!burst[i]->submit_aborted) {
                        ++actually_submitted;
                    }
                    in_flight_[in_flight_tail_ & (kBatchPoolSize - 1u)] = burst[i];
                    ++in_flight_tail_;
                    ++in_flight_count_;
                }
                if (actually_submitted != 0u) {
                    submitted_batches_.fetch_add(actually_submitted, std::memory_order_relaxed);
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
                if (trace_latency && batch->enqueue_ts_ns != 0ull) [[unlikely]] {
                    const u64 pop_ns = SubmitLatencyTrace::NowNs();
                    if (pop_ns >= batch->enqueue_ts_ns) {
                        SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::RingQueue,
                                                     pop_ns - batch->enqueue_ts_ns);
                    }
                }
                did_work = true;
                if (hooks_.submit_batch) {
                    hooks_.submit_batch(*batch);
                } else if (hooks_.submit_batches) {
                    hooks_.submit_batches(std::span<DirectSubmitBatch* const>{&batch, 1u});
                }
                if (!batch->submit_aborted) {
                    submitted_batches_.fetch_add(1u, std::memory_order_relaxed);
                }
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
